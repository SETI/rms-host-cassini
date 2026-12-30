##########################################################################################
# host_cassini/oops/vims.py
#
# Known shortcomings:
#
# For SAMPLING_MODE_ID == "UNDER" (aka Nyquist sampling), the FOV boundary will be
# be slightly off because an FOV object cannot handle overlapping, double-sized pixels.
# The proper boundary is 1/64th larger along the line direction to account for the larger
# pixel.
##########################################################################################
"""The host for the Cassini Visual and Infrared Mapping Spectrometer (VIMS)."""

import re

import numpy as np
from numpy.lib.stride_tricks import as_strided

import julian

from filecache import FCPath
from pdsparser import Pds3Label

import oops
from oops.host import HostFormatError, HostIndexError, WrongHostError
from ._cassini import (_Cassini, _cassini_obs_id_code, _file_errors,
                       _fix_cassini_ring_target, _label_dict, _metadata_subfields,
                       _pds3_options_with_defaults, _with_mission_phase, _without_nulls)

__all__ = ['CassiniVIMS']

# Timing correction as of 1/9/15 -- MRS
# EXTRA_INTERSAMPLE_DELAY =  0.000363     # observed empirically in V1555349441
# TIME_CORRECTION         = -0.337505

_TIME_FACTOR = 1.01725

# From Matt Hedman's IDL program navims.pro
#
# vims_params=fltarr(6)
# vims_params(0)=0.495e-3 ;pixel size of IR channels (rad) ;070910
# vims_params(1)=0.506e-3 ; pixel size of VIS channels (rad)
# vims_params(2)=-1.7 ; VIS offset x (in pixels)
# vims_params(3)=+1.5 ; VIS offset z (in pixels)
# vims_params(4)=1.98; HI-RES IR
# vims_params(5)=2.99; HI-RES VIS
#
# xi=(xo-1+i-31.5)*vims_params[0]
# zi=(zo-1+j-31.5)*vims_params[0]
# xv=(xo-1+i-31.5+vims_params[2])*vims_params[1]
# zv=(zo-1+j-31.5+vims_params[3])*vims_params[1]
#
# if hires(0) eq 1 then begin
#     hrf=vims_params(4)
#     xi=(xo-1+sq(1)/2./hrf+i/hrf-31.5)*vims_params[0]
# end
#
# if hires(1) eq 1 then begin
#     hrf=vims_params(5)
#     xv=(xo-1+sq(1)/hrf+i/hrf-31.5 +vims_params[2])*vims_params[1]
#     zv=(zo-1-0+sq(3)/hrf+j/hrf-31.5 +vims_params[3])*vims_params[1]
# end
#
# aimpointi=[xi,zi]
# aimpointv=[xv,zv]

_IR_NORMAL_PIXEL  = 0.495e-3
_VIS_NORMAL_PIXEL = 0.506e-3

_VIS_HIRES_FACTOR = 2.99

_IR_NORMAL_SCALE  = oops.Pair((_IR_NORMAL_PIXEL,  _IR_NORMAL_PIXEL))
_VIS_NORMAL_SCALE = oops.Pair((_VIS_NORMAL_PIXEL, _VIS_NORMAL_PIXEL))

_VIS_HIRES_SCALE = oops.Pair((_VIS_NORMAL_PIXEL/_VIS_HIRES_FACTOR,
                              _VIS_NORMAL_PIXEL/_VIS_HIRES_FACTOR))

_IR_OVER_VIS = _IR_NORMAL_PIXEL / _VIS_NORMAL_PIXEL

_VIS_FULL_FOV = oops.fov.FlatFOV(_VIS_NORMAL_SCALE, oops.Pair((64,64)))

# TARGET_NAME in a VIMS label -> the target body; "NONE" if no body was targeted
_TARGET_NAME_REPAIRS = {
    'DARK SKY': 'NONE',
    'DUST'    : 'NONE',
    'OTHER'   : 'NONE',
    'SKY'     : 'NONE',
    'UNK'     : 'NONE',
}

# These are star targets and need to be defined as LightSources
_TARGET_STARS = {'FOMALHAUT', 'SPICA'}

# These are repairs to star names embedded in the OBSERVATION_ID
# A second value is an alternative name.
_OBS_CODE_REPAIRS = {
    'ALCENA'    : 'alf01 Cen',
    'ALPBO'     : 'alf Boo',
    'CWSTAR'    : 'CW Leo',
    'GAMCRUETA' : 'gam Cru',
}

# Names for the `select` option of from_file() -> index in the returned (vis, ir) pair
_CHANNEL_NAMES = {'VIS': 0, 'IR': 1}

# The index does not record a cube's band count, which varies with the mission phase
# rather than with any index column. Observations from an index use this value, which
# only matters for reading data, never for geometry.
_INDEX_BANDS = 352

# A POINT or OCCULTATION row records SWATH_WIDTH = SWATH_LENGTH = 1, which is not the
# cube's shape, and the row's timing does not constrain the shape either: tour cubes are
# 64 x 64 even when STOP_TIME implies fewer lines. Nearly every such cube fills the
# 64-line buffer: every cruise POINT cube is 1 sample wide and 97% are 64 lines, and at
# least 97% of OCCULTATION cubes are 64 x 64.
_CORE_ITEMS_FROM_MODE = {'POINT'      : (1, _INDEX_BANDS, 64),
                         'OCCULTATION': (64, _INDEX_BANDS, 64)}

# The corrections to the text of a VIMS product label, as (pattern, replacement), which
# CassiniVIMS._correct_label_text applies before the parser reads the label. Each is for
# a defect that the strict parser refuses, and changes only the text that has the
# defect.
_LABEL_CORRECTIONS = (
    # An unquoted N/A inside a set:
    #     GAIN_MODE_ID                     = (N/A, LOW)
    # The N/A is quoted.
    (r'(?<=[(,])([ \t]*)N/A(?=[ \t]*[,)])', r'\1"N/A"'),
    # A comment that opens on the line of a value and closes on the next line, which no
    # PDS3 parser accepts, because a PDS3 comment ends on the line where it starts:
    #     SNAPSHOT_MODE_FLAG               = OFF/* IR high resolution,
    #                                          IR low resolution, Visible (degree K) */
    # The two lines of the comment are joined.
    (r'(/\*(?:[^*\n]|\*(?!/))*)\n([^\n]*?\*/)', r'\1 \2'),
)

# The SPICE frames of the VIS channel, the IR channel, and the IR channel's solar port
_VIS_FRAME_NAME    = 'CASSINI_VIMS_V'
_IR_FRAME_NAME     = 'CASSINI_VIMS_IR'
_IR_SOL_FRAME_NAME = 'CASSINI_VIMS_IR_SOL'
_FRAME_IDS = {_VIS_FRAME_NAME: -82370, _IR_FRAME_NAME: -82371, _IR_SOL_FRAME_NAME: -82372}

##########################################################################################
# FMT files have fixed values
##########################################################################################

_CORE_DESCRIPTION_FMT = Pds3Label("""\
  CORE_ITEM_BYTES                = 2
  CORE_ITEM_TYPE                 = SUN_INTEGER
  CORE_BASE                      = 0.0
  CORE_MULTIPLIER                = 1.0
  CORE_VALID_MINIMUM             = -4095
  CORE_NULL                      = -8192
  CORE_LOW_REPR_SATURATION       = -32767
  CORE_LOW_INSTR_SATURATION      = -32766
  CORE_HIGH_REPR_SATURATION      = -32764
  CORE_HIGH_INSTR_SATURATION     = -32765
  CORE_MINIMUM_DN                = -122
  CORE_NAME                      = "RAW DATA NUMBER"
  CORE_UNIT                      = DIMENSIONLESS
""", method='fast').as_dict()

_SUFFIX_DESCRIPTION_FMT = Pds3Label("""\
  GROUP                          = SAMPLE_SUFFIX
    SUFFIX_NAME                  = BACKGROUND
    SUFFIX_UNIT                  = DIMENSIONLESS
    SUFFIX_ITEM_BYTES            = 4
    SUFFIX_ITEM_TYPE             = SUN_INTEGER
    SUFFIX_BASE                  = 0.0
    SUFFIX_MULTIPLIER            = 1.0
    SUFFIX_VALID_MINIMUM         = 0
    SUFFIX_NULL                  = -8192
    SUFFIX_LOW_REPR_SAT          = -32767
    SUFFIX_LOW_INSTR_SAT         = -32766
    SUFFIX_HIGH_REPR_SAT         = -32764
    SUFFIX_HIGH_INSTR_SAT        = -32765
  END_GROUP                      = SAMPLE_SUFFIX

  GROUP                          = BAND_SUFFIX
    SUFFIX_NAME                  = (X_SCAN_DRIVE_CURRENT,
                                    Z_SCAN_DRIVE_CURRENT,
                                    X_SCAN_MIRROR_POSITION,
                                    Z_SCAN_MIRROR_POSITION)
    SUFFIX_UNIT                  = (DIMENSIONLESS,DIMENSIONLESS,
                                    DIMENSIONLESS,DIMENSIONLESS)
    SUFFIX_ITEM_TYPE             = (SUN_INTEGER,SUN_INTEGER,
                                    SUN_INTEGER,SUN_INTEGER)
    SUFFIX_ITEM_BYTES            = (4,4,4,4)
    SUFFIX_BASE                  = (0.0,0.0,0.0,0.0)
    SUFFIX_MULTIPLIER            = (1.0,1.0,1.0,1.0)
    SUFFIX_VALID_MINIMUM         = (0,0,0,0)
    SUFFIX_NULL                  = (-8192,-8192,-8192,-8192)
    SUFFIX_LOW_REPR_SAT          = (-32767,-32767,-32767,-32767)
    SUFFIX_LOW_INSTR_SAT         = (-32766,-32766,-32766,-32766)
    SUFFIX_HIGH_INSTR_SAT        = (-32765,-32765,-32765,-32765)
    SUFFIX_HIGH_REPR_SAT         = (-32764,-32764,-32764,-32764)
  END_GROUP                      = BAND_SUFFIX
""", method='fast').as_dict()

_BAND_BIN_CENTER_FMT = Pds3Label("""\
  GROUP                          = BAND_BIN
    BAND_BIN_CENTER = (0.35,0.36,0.37,0.37,0.38,0.39,0.40,0.40,0.41,0.42,
      0.42,0.43,0.44,0.45,0.45,0.46,0.47,0.48,0.49,0.49,0.50,0.51,0.51,0.52,
      0.53,0.53,0.54,0.55,0.56,0.56,0.57,0.58,0.59,0.59,0.60,0.61,0.62,0.62,
      0.63,0.64,0.64,0.65,0.66,0.67,0.67,0.68,0.69,0.70,0.70,0.71,0.72,0.72,
      0.73,0.74,0.75,0.75,0.76,0.77,0.78,0.78,0.79,0.80,0.81,0.81,0.82,0.83,
      0.83,0.84,0.85,0.86,0.86,0.87,0.88,0.89,0.89,0.90,0.91,0.92,0.92,0.93,
      0.94,0.94,0.95,0.96,0.97,0.97,0.98,0.99,1.00,1.00,1.01,1.02,1.02,1.03,
      1.04,1.05,0.863,0.879,0.896,0.912,0.928,0.945,0.961,0.977,0.994,1.010,
      1.026,1.043,1.060,1.077,1.093,1.109,1.125,1.142,1.159,1.175,1.191,1.207,
      1.224,1.240,1.257,1.273,1.290,1.306,1.322,1.338,1.355,1.372,1.388,1.404,
      1.421,1.437,1.453,1.470,1.487,1.503,1.519,1.535,1.552,1.569,1.585,1.597,
      1.620,1.637,1.651,1.667,1.684,1.700,1.717,1.733,1.749,1.766,1.783,1.799,
      1.815,1.831,1.848,1.864,1.882,1.898,1.914,1.930,1.947,1.964,1.980,1.997,
      2.013,2.029,2.046,2.063,2.079,2.095,2.112,2.128,2.145,2.162,2.178,2.194,
      2.211,2.228,2.245,2.261,2.277,2.294,2.311,2.328,2.345,2.363,2.380,2.397,
      2.413,2.430,2.446,2.462,2.479,2.495,2.512,2.528,2.544,2.559,2.577,2.593,
      2.610,2.625,2.642,2.656,2.676,2.691,2.707,2.728,2.743,2.758,2.776,2.794,
      2.811,2.827,2.845,2.861,2.877,2.894,2.910,2.926,2.942,2.958,2.972,2.996,
      3.009,3.025,3.043,3.059,3.075,3.092,3.107,3.125,3.142,3.158,3.175,3.192,
      3.209,3.227,3.243,3.261,3.278,3.294,3.311,3.328,3.345,3.361,3.377,3.394,
      3.410,3.427,3.444,3.460,3.476,3.493,3.508,3.525,3.542,3.558,3.575,3.591,
      3.609,3.626,3.644,3.660,3.678,3.695,3.712,3.729,3.746,3.763,3.779,3.796,
      3.812,3.830,3.846,3.857,3.877,3.894,3.910,3.926,3.943,3.959,3.975,3.992,
      4.008,4.024,4.042,4.058,4.076,4.092,4.110,4.127,4.144,4.161,4.178,4.193,
      4.206,4.219,4.237,4.255,4.273,4.292,4.310,4.328,4.346,4.361,4.378,4.393,
      4.410,4.427,4.443,4.461,4.477,4.495,4.511,4.529,4.547,4.563,4.581,4.598,
      4.615,4.631,4.649,4.665,4.682,4.698,4.715,4.732,4.749,4.765,4.782,4.798,
      4.815,4.831,4.848,4.864,4.881,4.898,4.915,4.932,4.949,4.967,4.984,5.001,
      5.017,5.036,5.052,5.069,5.086,5.102)
    BAND_BIN_UNIT                = MICROMETER
    BAND_BIN_ORIGINAL_BAND = (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,
      19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,
      43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,
      67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,
      91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,
      111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,
      129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,
      147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,
      165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,
      183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,
      201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,
      219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,
      237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,
      255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,
      273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,
      291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,
      309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,
      327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,
      345,346,347,348,349,350,351)
  END_GROUP                      = BAND_BIN
""", method='fast').as_dict()

# (detector, sampling) -> undersampling factors (u,v) of a VIMS pixel
_SHRINKAGE = {
    ('IR',  'NORMAL'): (1,1),
    ('IR',  'HI-RES'): (2,1),
    ('IR',  'UNDER' ): (2,1),
    ('VIS', 'NORMAL'): (1,1),
    ('VIS', 'HI-RES'): (3,3),
}


class CassiniVIMS(oops.Host):
    """The Cassini VIMS host: Observation constructors for VIS and IR cubes."""

    #: The name under which this host registers with :class:`~oops.host.host_.Host` and
    #: that appears in its error messages.
    NAME = 'Cassini VIMS'

    # The order of the supplements is SETI/rms-data-projects#257 item 1.
    #
    #: A supplement can list the cubes in another order than the index, so each index row
    #: is paired with the supplement row for the same cube.
    MERGE_SUPPLEMENT_BY_FILE = True

    #: The VIMS index gives each cube's file in the columns VOLUME_ID, PATH_NAME and
    #: FILE_NAME, as "COVIMS_0001", "/data/1999010T054026_1999010T060958" and
    #: "v1294638283_1.qub"; the supplement gives the label of the same cube.
    INDEX_FILE_KEY = ('VOLUME_ID', 'PATH_NAME', 'FILE_NAME')

    _initialized = False

    @staticmethod
    def from_file(fileinfo, *, pds3_options=None, select=None, astrometry=False,
                  target=None, lightsource=None, path=None, frame=None, cadence=None,
                  fov=None, calibrations=None, timeshift=None, navigation=None,
                  tracker=None, parallel=None):
        """A pair of Observations based on a Cassini VIMS cube or its PDS3 label.

        Given the detached PDS3 label, the label is read and, unless `astrometry` is
        True, so is the cube that its ^QUBE pointer names. Given the cube, its attached
        label is read and, unless `astrometry` is True, so is its array. A label is
        parsed with the "strict" method unless `pds3_options` gives another, after the
        corrections of the known defects of the archive's labels.

        Parameters:
            fileinfo (str | pathlib.Path | FCPath | Pds3Label): The path to a VIMS cube
                in ISIS format, the path to its detached PDS3 label, or the parsed label.
            pds3_options (dict[str, Any], optional): Any keyword arguments and their
                values to be passed to the :class:`~pdsparser.Pds3Label` parser. The
                method is "strict" unless they give another. The label is always read
                with ``sources=True``, for the text of each time, but its "_source"
                entries appear in `label_dict` and `dict` only if these options give
                ``sources=True``, as those of :meth:`oops.host.Host.from_file` do.
            select (int | slice | str | tuple[int | slice | str, ...], optional): An
                index, slice, or tuple of indices and slices to apply to the returned
                (vis, ir) pair. A channel can also be chosen by name, "VIS" or "IR"
                (without regard to case). For example, `select=1` or `select='IR'` returns
                only the IR observation.
            astrometry (bool, optional): True to specify that the returned Observations
                will only be used for timing and astrometry. In this case, no data arrays
                are read and returned in the Observations.
            target (str | oops.Body, optional): Override for the target Body of both
                observations, which is otherwise derived from TARGET_NAME in the label.
                Use "NONE" for inertial pointing, indicating that no Solar System body
                was tracked.
            lightsource (oops.LightSource, optional): Override for the LightSource of both
                observations, which is otherwise the star when TARGET_NAME is FOMALHAUT
                or SPICA, then the star that OBSERVATION_ID names, when it names one that
                oops knows, and the Sun if neither.
            path (str | oops.Path, optional): Override for the Path of the observer.
            frame (str | oops.Frame, optional): Override for the Frame of both channels,
                such as a :class:`~oops.frame.Cmatrix`, used as given.
            cadence (oops.Cadence, optional): Override for the Cadence of the observation.
            fov (oops.FOV, optional): Override for the default FOV of the observing
                instrument. Note that this should only be used if either the IR or VIS
                channel has been explicitly chosen using `select`.
            calibrations (oops.Calibration | list[oops.Calibration], optional): The
                calibrations to attach in place of the host's. None keeps the host's
                calibrations and an empty list gives none.
            timeshift (tuple[float, str], optional): Assign a Fittable time shift to one
                or more attributes of each Observation. The first item is the initial time
                shift in seconds. The second item is a string indicating which attributes
                are to be time-shifted: "T" for the start/stop time, "P" for the path,
                and/or "F" for the frame. If multiple letters are given, the time shifts
                are coupled to whichever attribute is listed first.
            navigation (tuple[float, ...], optional): Two or three rotation angles in
                radians to apply to the frame in order to align the calculated geometry
                with the observed geometry. In this case, a fittable Navigation frame
                wraps the default frame. Specify three angles to include a rotation about
                the optic axis or two for a pointing offset without rotation. Use (0,0) or
                (0,0,0) as the input if you have no starting guess.
            tracker (str, optional): Assign a TrackerFrame to each Observation, to ensure
                that the target body remains at a fixed position within the FOV. Use one
                of "start", "midtime", and "end", indicating the time within the
                Observation at which the target body's calculated position within the FOV
                is accurate.
            parallel (Observation, optional): A parallel Observation (same origin and
                time, different frame and FOV) relative to which each Observation has a
                fixed offset. Note that no more than one of `parallel` and `tracker` can
                be specified.

        Returns:
            tuple[Observation | None, Observation | None] | Observation | None: Without
            `select`, the pair (vis, ir), in which a channel that is off is None. With
            `select`, the observation chosen by an index or name, or a tuple of the
            observations chosen by a slice or a tuple.

            Each observation has subfields `dict`, `host`, `instrument`, `detector`,
            `sampling`, `spice_kernels` (the basenames of the furnished SPICE kernels that
            apply to the observation, with no C kernel when `frame` is given),
            `spice_to_frame` (the identity, because the observation's frame is the SPICE
            frame itself), `spice_frame_name`,
            `spice_frame_id`, `ck_object_id` (-82000), `ck_sclk_id` (-82) and
            `spice_frame_is_frozen` (False); `label_target`, `observation_id`,
            `spacecraft_clock_start_count` and `spacecraft_clock_stop_count` when the
            label gives their items; `exposure_start_sclk`, `exposure_midtime_sclk` and
            `exposure_end_sclk`, the spacecraft clock at the start, the middle and the end
            of the observation's exposure, after any `cadence` or `timeshift` override, as
            the text that ``cspyce.sce2s`` gives for each time, partition included, such
            as "1/1467332655.026", each absent when the clock kernel does not cover its
            time (these, not the label's counts, mark the exposure); `filepath`,
            `basename` and `image_url`, which
            name the cube; `image_abspath` when the cube was read; `label_url`,
            `label_abspath` and `label_dict`, the parsed detached label, when it was
            read; `header_dict`, the parsed attached label of the cube, when `fileinfo`
            is the cube; and `data` unless `astrometry` is True. `label_dict` and
            `header_dict` are as the parser gives them. `dict` is whichever of them was
            read, in a standard form, without the values that PDS3 writes for no value
            ("UNK", "UNKNOWN", "N/A", "NULL", "NOT APPLICABLE", "---" or the empty
            string), each of which is left out, or None in a list, and with
            MISSION_PHASE_NAME as the phase of the observation's start time in the
            host's table of mission phases, in upper case, which is left out if the
            time is in none of them. In that form, the cube's description is under both
            "QUBE" and "SPECTRAL_QUBE", the items of a
            cube's own label that do not describe its structure are also at the top
            level, and a detached label also holds the items of the VIMS format files,
            such as CORE_NAME.

            Every date and time in `label_dict`, `header_dict` and `dict`, within an
            object or a list too, is the text that the label writes, character for
            character, such as "2017-213T11:30:47.891". The keys that the label parser
            adds, such as "START_TIME_fmt", are as it gives them. The observation's times
            come from the label's text at its full precision.

        Raises:
            TypeError: If a keyword argument is not one of those listed.
            FileNotFoundError: If the file, or the cube that a label read without
                `astrometry` names, does not exist.
            OSError: If the file, or the file that a label read without `astrometry`
                names, cannot be read.
            oops.host.HostFormatError: If the label or the cube cannot be read or
                interpreted: if the label lacks an item that the observation needs, gives
                an invalid one or describes an unsupported option, or if the cube ends
                before the array that its label describes. Subclass
                oops.host.PdsHostError is raised if the label cannot be parsed. Each
                message names the file.
            OopsValueError: Before any file is read, if `pds3_options` names an option
                that the PDS3 label parser does not accept or an invalid method; if the
                parser cannot convert a value in the label, such as the date 2005-02-30.
            oops.host.WrongHostError: If the file is not a Cassini VIMS file.
            KeyError | RuntimeError: If no spacecraft clock kernel is furnished; the
                type depends on the error action of cspyce.
        """

        # The options are checked first, so that an invalid call leaves the host
        # uninitialized and a later explicit initialize() still takes effect
        pds3_options = _pds3_options_with_defaults(pds3_options)

        CassiniVIMS.initialize()  # define everything the first time through; use
                                  # defaults unless initialize() was called explicitly.

        # Define the overrides
        overrides = {
            'target'      : target,
            'lightsource' : lightsource,
            'path'        : path,
            'frame'       : frame,
            'cadence'     : cadence,
            'fov'         : fov,
            'calibrations': calibrations,
            'timeshift'   : timeshift,
            'navigation'  : navigation,
            'tracker'     : tracker,
            'parallel'    : parallel,
        }

        given = fileinfo.filepath if isinstance(fileinfo, Pds3Label) else fileinfo
        with _file_errors(given):
            # Read with the source text of each value, which gives each time's text
            fileinfo = CassiniVIMS._read_fileinfo(fileinfo, formats='P',
                                                  astrometry=astrometry,
                                                  pds3_options={**pds3_options,
                                                                'sources': True})

            # A detached label names its cube; a cube holds its own label. The cube's
            # label holds most items inside its QUBE object, which the standard form
            # copies to the top.
            content = _label_dict(fileinfo, pds3_options, CassiniVIMS._correct_label_text)
            label = CassiniVIMS._standard_label(dict(content))
            subfields = _metadata_subfields(_without_nulls(label))
            filepath = FCPath(fileinfo.filepath)
            if filepath.suffix.lower() == '.lbl':
                (image_path, label_path) = (filepath.parent / content['^QUBE'], filepath)
                subfields['label_dict'] = content
            else:
                (image_path, label_path) = (filepath, None)
                subfields['header_dict'] = content

            # Define and select the object(s)
            pair = CassiniVIMS._make_observations(label, image_path=image_path,
                                                  label_path=label_path,
                                                  astrometry=astrometry,
                                                  overrides=overrides,
                                                  subfields=subfields)
        return oops.Host._apply_select(pair, select, _CHANNEL_NAMES)

    @staticmethod
    def from_index(filepath, *, supplement=oops.Host.SUPPLEMENT, label=None,
                   row_dicts=None, pds3_options=None, filter=None, select=None,
                   target=None, lightsource=None, path=None, frame=None, cadence=None,
                   fov=None, calibrations=None, timeshift=None, navigation=None,
                   tracker=None, parallel=None):
        """An iterator over Observations, one entry for each row of a data file index.

        It reads a metadata index of the PDS Ring-Moon Systems Node, such as
        metadata/COVIMS_0xxx/COVIMS_0001/COVIMS_0001_index.lbl, with its supplement,
        which a VIMS index needs. The call reads the labels of both tables; the rows are
        read as the iteration proceeds, 100 at a time, and each row's observations are
        built when the iteration reaches it. A caller that needs ``len()`` or indexing
        wraps the call in ``list()``.

        Each index row is paired with the supplement row for the same cube, wherever it
        is in the supplement: the index's VOLUME_ID, PATH_NAME and FILE_NAME, which name
        the cube, name the same file as the supplement's VOLUME_ID and
        FILE_SPECIFICATION_NAME, which name its label, compared without regard to case or
        extension. Every other column that the two tables share must agree.

        The observations are for astrometry only and have no `data`. The shape and the
        exposures are the index's best guess: a row records the swath but not the cube's
        band count, so each label's CORE_ITEMS lists a nominal 352 bands. A row does not
        record the pixel count of a POINT or OCCULTATION cube either; nearly every such
        cube fills the full 64-line buffer, so its observations assume 1 x 64 (POINT) or
        64 x 64 (OCCULTATION) pixels with nominal timing. A channel whose recorded
        exposure is a placeholder (zero or negative) is treated as off, because only the
        cube's label holds its real exposure.

        Parameters:
            filepath (str | pathlib.Path | FCPath): The full path to the PDS label of a
                data file index.
            supplement (str | pathlib.Path | FCPath | object, optional): The path to the
                PDS label of the supplemental index file, in any directory. The default,
                `oops.Host.SUPPLEMENT`, reads the file beside `filepath` whose name has
                "_supplemental_index" in place of "_index". None raises an error, because
                the supplement is required.
            label (Pds3Label, optional): The PDS label of `filepath` if it has already
                been read.
            row_dicts (collections.abc.Iterable[dict[str, Any]], optional): The rows of
                the index, already merged with the supplement, one dictionary per row, if
                `filepath` has already been read. If provided, the tables are not read
                and `supplement` is ignored.
            pds3_options (dict[str, Any], optional): Any keyword arguments and their
                values to be passed to the :class:`~pdsparser.Pds3Label` parser, with
                which the label of the index, and with their method the label of the
                supplement, are parsed. The method is "strict" unless they give another.
            filter (dict[str, Any], optional): A dictionary of index column names and
                their values or a set or tuple of values. If provided, only rows of the
                index in which each named column equals the value, falls in the set of
                values, or falls in a range defined by a tuple of two values, will be
                included.
            select (int | slice | str | tuple[int | slice | str, ...]): An index, slice,
                or tuple of indices and slices to apply to each row's (vis, ir) pair. A
                channel can also be chosen by name, "VIS" or "IR".
            target (str | oops.Body, optional): Override for the default target Body of
                every observation. Use "NONE" for inertial pointing, indicating that no
                Solar System body was tracked.
            lightsource (oops.LightSource, optional): Override for the default LightSource
                of every observation.
            path (str | oops.Path, optional): Override for the Path of the observer.
            frame (str | oops.Frame, optional): Override for the Frame of the observing
                instrument, such as a :class:`~oops.frame.Cmatrix`, used as given.
            cadence (oops.Cadence, optional): Override for the Cadence of the observation.
            fov (oops.FOV, optional): Override for the default FOV of the observing
                instrument. Note that this should only be used if either the IR or VIS
                channel has been explicitly chosen using `select`.
            calibrations (oops.Calibration | list[oops.Calibration], optional): The
                calibrations to attach in place of the host's. None keeps the host's
                calibrations and an empty list gives none.
            timeshift (tuple[float, str], optional): Assign a Fittable time shift to one
                or more attributes of the Observation. The first item is the initial time
                shift in seconds. The second item is a string indicating which attributes
                are to be time-shifted: "T" for the start/stop time, "P" for the path,
                and/or "F" for the frame. If multiple letters are given, the time shifts
                are coupled to whichever attribute is listed first.
            navigation (tuple[float, ...], optional): Two or three rotation angles in
                radians to apply to the frame in order to align the calculated geometry
                with the observed geometry. In this case, a fittable Navigation frame
                wraps the default frame. Specify three angles to include a rotation about
                the optic axis or two for a pointing offset without rotation. Use (0,0) or
                (0,0,0) as the input if you have no starting guess.
            tracker (str, optional): Assign a TrackerFrame to the Observation, to ensure
                that the target body remains at a fixed position within the FOV. Use one
                of "start", "midtime", and "end", indicating the time within the
                Observation at which the target body's calculated position within the FOV
                is accurate.
            parallel (Observation, optional): A parallel Observation (same origin and
                time, different frame and FOV) relative to which this Observation has a
                fixed offset. Note that no more than one of `parallel` and `tracker` can
                be specified.

        Returns:
            collections.abc.Iterator[tuple[Observation | None, Observation | None] |
            Observation | None]: For every filtered row of the index, in index order, the
            (vis, ir) pair, in which a channel that is off is None, or the observation or
            tuple of observations chosen by `select`. Each observation has the subfields
            of :meth:`from_file` with `astrometry` True, except `label_dict` and the file
            subfields: `filepath` is the row's VOLUME_ID and FILE_SPECIFICATION_NAME
            joined by "/", relative to the root of the volumes, and `basename` is the
            file name. `dict` is the merged row as the tables give it, with the "_mask"
            entry of each column and MISSION_PHASE_NAME as the phase of the
            observation's start time in the host's table of mission phases, in upper
            case, which is left out if the time is in none of them.
            `exposure_start_sclk`, `exposure_midtime_sclk` and `exposure_end_sclk` come
            from the observation's own exposure, as in :meth:`from_file`.

        Raises:
            TypeError: When called, if a keyword argument is not one of those listed.
            FileNotFoundError: If the label of `filepath` or of the supplement does not
                exist; when the iteration starts, if a table file does not exist.
            OSError: When called, if a label cannot be read; when the iteration starts,
                if a table file cannot be read.
            oops.host.HostIndexError: When called, if `supplement` is None while
                `row_dicts` is not given, or if the label of the index or the supplement
                does not describe a table that can be read; during the iteration, as the
                reading of the rows finds that the supplement does not match the index.
            OopsValueError: When called, if `pds3_options` names an option that the PDS3
                label parser does not accept or an invalid method, or if the parser
                cannot convert a value in the label of the index or the supplement.
            oops.host.PdsHostError: If the PDS3 label of the index or the supplement
                cannot be parsed.
            oops.host.WrongHostError: If `filepath` is not a Cassini VIMS index file.
            KeyError | RuntimeError: During the iteration, if no spacecraft clock kernel
                is furnished; the type depends on the error action of cspyce.
        """

        # The keyword `filter` shadows the built-in on purpose: it is the public
        # keyword of from_index in oops and in every host, and the built-in is not
        # used here.

        # The arguments are checked first, so that an invalid call leaves the host
        # uninitialized and a later explicit initialize() still takes effect
        if supplement is None and row_dicts is None:
            raise HostIndexError(f'Cassini VIMS index needs its supplemental index: '
                                 f'{filepath}')
        pds3_options = _pds3_options_with_defaults(pds3_options)

        CassiniVIMS.initialize()

        # Every column that the two tables share, other than the file keys, gives the same
        # value in both, so the default check of a pair holds for every VIMS index
        rows = CassiniVIMS._index_rows(filepath, supplement=supplement, label=label,
                                       row_dicts=row_dicts, pds3_options=pds3_options,
                                       filter=filter)

        overrides = {
            'target'      : target,
            'lightsource' : lightsource,
            'path'        : path,
            'frame'       : frame,
            'cadence'     : cadence,
            'fov'         : fov,
            'calibrations': calibrations,
            'timeshift'   : timeshift,
            'navigation'  : navigation,
            'tracker'     : tracker,
            'parallel'    : parallel,
        }

        # Build each row's observations when the iteration reaches it
        def observations():
            """Generate the observations of each filtered row."""

            for row_dict in rows:
                image_path = (str(row_dict['VOLUME_ID']) + '/'
                              + str(row_dict['FILE_SPECIFICATION_NAME']))
                pair = CassiniVIMS._make_observations(
                    CassiniVIMS._label_from_index_row(row_dict), image_path=image_path,
                    label_path=None, astrometry=True, overrides=overrides,
                    subfields=_metadata_subfields(row_dict))
                yield oops.Host._apply_select(pair, select, _CHANNEL_NAMES)

        return observations()

    @staticmethod
    def _standard_label(label):
        """A VIMS label dictionary in a standard form, whether from ISIS or PDS3.

        Parameters:
            label (dict[str, Any]): The dictionary from an ISIS header or a detached PDS3
                label. It is modified in place.

        Returns:
            dict[str, Any]: The label with standardized keywords. The cube's description
            is under both "QUBE" and "SPECTRAL_QUBE" and the non-structural keywords are
            at the top level.
        """

        # Convert ISIS .qub info to a standard PDS3 label dictionary
        if 'QUBE' in label:

            # PDS3 labels use "SPECTRAL_QUBE" in place of "QUBE"
            label['SPECTRAL_QUBE'] = label['QUBE']

            # Copy the non-structural items to the top-level dictionary
            for (key, value) in label['QUBE'].items():
                if (key in {'AXES', 'AXIS_NAME'}
                        or key[:5] == 'CORE_'
                        or key[:7] in {'SUFFIX_', 'SAMPLE_', 'BAND_SU'}):
                    continue
                label[key] = value

            # Rename "PACKING" to "PACKING_FLAG"
            label['PACKING_FLAG'] = label['PACKING']
            return label

        # Otherwise, convert PDS3 label info to a standard ISIS dictionary, inserting the
        # info from the .FMT files
        label['SPECTRAL_QUBE'] = {**label['SPECTRAL_QUBE'], **_CORE_DESCRIPTION_FMT,
                                  **_SUFFIX_DESCRIPTION_FMT}
        label.update(_BAND_BIN_CENTER_FMT)

        # ISIS labels use "QUBE" in place of "SPECTRAL_QUBE"
        label['QUBE'] = label['SPECTRAL_QUBE']
        return label

    @staticmethod
    def _label_from_index_row(row_dict):
        """A VIMS label dictionary in the standard form of :meth:`_standard_label`, built
        from one row of an index merged with its supplemental index.

        Parameters:
            row_dict (dict[str, Any]): The merged row. It is not modified.

        Returns:
            dict[str, Any]: A copy of `row_dict`, plus a "SPECTRAL_QUBE" (also "QUBE")
            whose CORE_ITEMS are (SWATH_WIDTH, 352, SWATH_LENGTH), or the nominal full
            buffer in POINT and OCCULTATION modes. The (IR, VIS) pairs POWER_STATE_FLAG,
            EXPOSURE_DURATION and SAMPLING_MODE_ID are built from the index's separate
            IR_ and VIS_ columns; a channel whose recorded exposure is zero or negative is
            marked off.
        """

        label = dict(row_dict)

        # Except in POINT and OCCULTATION modes, the cube's samples and lines are the
        # swath's width and length
        mode = row_dict['INSTRUMENT_MODE_ID']
        if mode in _CORE_ITEMS_FROM_MODE:
            core_items = _CORE_ITEMS_FROM_MODE[mode]
        else:
            core_items = (row_dict['SWATH_WIDTH'], _INDEX_BANDS, row_dict['SWATH_LENGTH'])
        label['SPECTRAL_QUBE'] = {'CORE_ITEMS': core_items}
        label['QUBE'] = label['SPECTRAL_QUBE']

        label['POWER_STATE_FLAG'] = (row_dict['IR_POWER_STATE_FLAG'],
                                     row_dict['VIS_POWER_STATE_FLAG'])

        label['EXPOSURE_DURATION'] = (row_dict['IR_EXPOSURE'], row_dict['VIS_EXPOSURE'])
        label['SAMPLING_MODE_ID'] = (row_dict['IR_SAMPLING_MODE_ID'],
                                     row_dict['VIS_SAMPLING_MODE_ID'])

        # The index sometimes records a -999 placeholder for the exposure of a channel
        # that is on; only the cube's label holds the real value. Without an exposure the
        # channel's cadence cannot be built, so the channel is treated as off.
        label['POWER_STATE_FLAG'] = tuple(
            'OFF' if texp <= 0. else flag
            for (flag, texp) in zip(label['POWER_STATE_FLAG'], label['EXPOSURE_DURATION'],
                                    strict=True))
        return label

    @staticmethod
    def _make_observations(label, *, image_path, label_path, astrometry, overrides,
                           subfields):
        """The VIS and IR observations described by a standardized VIMS label.

        Parameters:
            label (dict): The label, as returned by :meth:`_standard_label` or
                :meth:`_label_from_index_row`.
            image_path (str | FCPath): The cube, an FCPath for a file and the relative
                path that the index gives for a row.
            label_path (FCPath | None): The detached PDS3 label that was read; None if
                none was.
            astrometry (bool): True to omit the data arrays.
            overrides (dict): The standard override options of :meth:`from_file`.
            subfields (dict[str, Any]): The subfields that come from the metadata, which
                each observation receives.

        Returns:
            tuple[Observation | None, Observation | None]: Observation, if any, for VIS
            and IR.

        Raises:
            HostFormatError: If some aspect of the label or file is not valid.
        """

        filepath = image_path   # named in errors
        qube_dict = label['SPECTRAL_QUBE']

        # Load any needed SPICE kernels
        tstart = julian.tdb_from_iso(label['START_TIME'])
        subfields = {**subfields, 'dict': _with_mission_phase(subfields['dict'], tstart)}
        tstop = julian.tdb_from_iso(label['STOP_TIME'])
        _Cassini.load_spks(tstart, tstop)
        using_cks =  overrides['frame'] is None
        if using_cks:
            _Cassini.load_cks(tstart, tstop)
            CassiniVIMS._define_frames()

        # Check power state of each channel: [0] is IR; [1] is VIS
        ir_is_off  = label['POWER_STATE_FLAG'][0] == 'OFF'
        vis_is_off = label['POWER_STATE_FLAG'][1] == 'OFF'

        ##################################################################################
        # Load the data arrays
        ##################################################################################

        (samples, bands, lines) = qube_dict['CORE_ITEMS']
        if bands not in (352, 256, 96):
            raise HostFormatError(f'unrecognized band axis size {bands} in {filepath}')

        if astrometry:  # always True for from_index()
            vis_data = None
            ir_data = None
            times = None
        else:
            data_file = image_path
            if label_path is None:      # the cube's own label gives the record
                header_recs = label['^QUBE'] - 1
            else:
                header_recs = label['^QUBE_offset'] - 1

            (array, times) = CassiniVIMS._load_data_and_times(data_file, header_recs,
                                                              label)

            if bands == 352:
                vis_data = array[:,:,:96]   # index order is [line, sample, band]
                ir_data  = array[:,:,96:]
            elif bands == 256:              # only happens in a few early cubes
                vis_data = None
                ir_data = array
            else:
                vis_data = array
                ir_data = None

        ##################################################################################
        # Define the FOVs
        ##################################################################################

        swath_width = label['SWATH_WIDTH']
        swath_length = label['SWATH_LENGTH']

        frame_size = swath_width * swath_length
        frames = (samples * lines) // frame_size
        if samples * lines != frames * frame_size:
            raise HostFormatError(f'mismatched array shape and size in {filepath}')

        # Replace multiple one-line frames by one frame, multiple lines
        if frames > 1 and frame_size != 1:
            if swath_length != 1:
                raise HostFormatError(f'invalid SWATH_LENGTH {swath_length} '
                                      f'in {filepath}')
            swath_length = frames
            lines = frames
            frame_size = swath_width * swath_length

        uv_shape = (swath_width, swath_length)

        x_offset = label['X_OFFSET']
        z_offset = label['Z_OFFSET']
        uv_los = (33. - x_offset, 33. - z_offset)

        vis_sampling = label['SAMPLING_MODE_ID'][1].strip()  # handle ' NORMAL'
        ir_sampling  = label['SAMPLING_MODE_ID'][0].strip()
        sampling = (vis_sampling, ir_sampling)

        # VIS FOV
        if vis_sampling == 'HI-RES':
            uv_los_hires = (_VIS_HIRES_FACTOR * uv_los[0] - uv_shape[0],
                            _VIS_HIRES_FACTOR * uv_los[1] - uv_shape[1])
            vis_fov = oops.fov.FlatFOV(_VIS_HIRES_SCALE, uv_shape, uv_los=uv_los_hires)

        elif uv_shape == (64,64):
            vis_fov = _VIS_FULL_FOV

        else:
            vis_fov = oops.fov.FlatFOV(_VIS_NORMAL_SCALE, uv_shape,
                                       uv_los=(_IR_OVER_VIS * uv_los[0],
                                               _IR_OVER_VIS * uv_los[1]))

        # Nyquist sampling
        # The VIMS IR sampling mode UNDER is untested.
        # In UNDER sampling the IR detector is twice the size of the sample spacing, so
        # the pixels overlap. An FOV cannot represent overlapping pixels, so the boundary
        # is slightly off, as noted at the top of this file. GapFOV models the opposite
        # case, pixels smaller than the sample spacing, so it does not apply here.
        ir_fov = oops.fov.FlatFOV(_IR_NORMAL_SCALE, uv_shape, uv_los=uv_los)

        ##################################################################################
        # Define the cadences
        ##################################################################################

        # Define cadences based on header parameters
        ir_texp  = label['EXPOSURE_DURATION'][0] * 0.001 * _TIME_FACTOR
        vis_texp = label['EXPOSURE_DURATION'][1] * 0.001 * _TIME_FACTOR

        # The exposure of the visible cadences has a floor, as in the reader of rms-oops.
        # A cube's label can give a zero or a -999 placeholder as the exposure of a VIS
        # channel that is on, which would make a cadence whose exposure is not positive;
        # the floor gives such a channel a negligible exposure instead. (The index reader
        # marks such a channel off, so it never reaches the cadences.)
        vis_texp_nonzero = max(vis_texp, 1.e-8)

        interframe_delay = label['INTERFRAME_DELAY_DURATION'] * 0.001 * _TIME_FACTOR
        interline_delay  = label['INTERLINE_DELAY_DURATION']  * 0.001 * _TIME_FACTOR

        # Adjust the timing of one line, multiple frames
        if frames > 1 and frame_size != 1:
            interline_delay = interframe_delay

        length_stride = max(ir_texp * swath_width, vis_texp) + interline_delay

        backplane_cadence = None

        # Define a cadence based on the time backplane, if it is present
        if times is None:
            pass

        elif label['OVERWRITTEN_CHANNEL_FLAG'] == 'ON':
            times = times.ravel()
            if times[0] >= times[1]:
                raise HostFormatError(f'invalid embedded times in {filepath}')
            if not vis_is_off:
                raise HostFormatError(f'OCCULTATION mode with VIS channel ON in '
                                      f'{filepath}')
            backplane_cadence = oops.cadence.Sequence(times, ir_texp)

        else:
            # Otherwise the embedded times just provide a better tstart. For a packed
            # cube, this approximates the per-frame times by the uniform header cadence.
            times = times.ravel()
            tstart = times[0]

        # The header cadence of each active channel. An unused channel's exposure can be
        # zero or a -999 placeholder, so no cadence is built for a channel that is off.
        if not vis_is_off:
            vis_header_cadence = oops.cadence.Metronome(tstart, length_stride,
                                                        vis_texp_nonzero, swath_length)
        if not ir_is_off:
            ir_fast_cadence = oops.cadence.Metronome(tstart, ir_texp, ir_texp,
                                                     swath_width)

        # At this point...
        #   vis_header_cadence  defined if the VIS channel is on, always 1-D.
        #   ir_fast_cadence     defined if the IR channel is on, always 1-D.
        #   backplane_cadence   defined if timing was recorded, always 1-D.

        ##################################################################################
        # Define the coordinate frames
        ##################################################################################

        ir_frame_name = _IR_FRAME_NAME
        if (label['TARGET_NAME'] == 'SUN' or '_SOL' in label['OBSERVATION_ID']):
            ir_frame_name = _IR_SOL_FRAME_NAME
        frame_names = (_VIS_FRAME_NAME, ir_frame_name)

        ##################################################################################
        # Define the Observation objects
        ##################################################################################

        vis_info = None
        ir_info  = None

        # POINT/OCCULTATION case
        if swath_width == 1 and swath_length == 1:

            # The IR raster's timing, which the VIS channel shares; not built when both
            # channels are off, because the IR exposure can then be a placeholder
            if backplane_cadence is None and not (ir_is_off and vis_is_off):
                fast_stride = ir_texp   # + EXTRA_INTERSAMPLE_DELAY
                fastcad = oops.cadence.Metronome(tstart, fast_stride, ir_texp, samples)

                slow_stride = ir_texp * samples + interline_delay
                slowcad = oops.cadence.Metronome(tstart, slow_stride, slow_stride, lines)

            # A cruise POINT cube usually keeps the VIS channel on: its pixels share the
            # IR raster's timing with the VIS exposure. A cube with embedded timing never
            # has VIS on, so the IR raster's cadences are always defined here.
            if not vis_is_off:
                viscad = oops.cadence.Metronome(tstart, fast_stride, vis_texp_nonzero,
                                                samples)
                viscad = oops.cadence.DualCadence(slowcad, viscad)
                vis_cadence = oops.cadence.ReshapedCadence(viscad, (samples*lines,))

                if vis_data is not None:
                    vis_data = vis_data.reshape((frames, 96))

                vis_info = (oops.observation.Pixel, ('t','b'), vis_cadence, vis_fov,
                            _VIS_FRAME_NAME)

            if not ir_is_off:
                if backplane_cadence is None:
                    fullcad = oops.cadence.DualCadence(slowcad, fastcad)
                    ir_cadence = oops.cadence.ReshapedCadence(fullcad, (samples*lines,))
                else:
                    ir_cadence = backplane_cadence

                if ir_data is not None:
                    ir_data = ir_data.reshape((frames, 256))

                ir_info = (oops.observation.Pixel, ('t','b'), ir_cadence, ir_fov,
                           ir_frame_name)

        # Single LINE case
        elif swath_length == 1:
            if not vis_is_off:
                if vis_data is not None:
                    vis_data = vis_data.reshape((samples, 96))

                vis_info = (oops.observation.Slit1D, ('u','b'),
                            oops.cadence.SnapCadence(tstart, vis_texp_nonzero),
                            vis_fov, _VIS_FRAME_NAME)

            if not ir_is_off:
                if ir_data is not None:
                    ir_data = ir_data.reshape((samples, 256))

                if backplane_cadence is not None:
                    ir_fast_cadence = backplane_cadence

                ir_info = (oops.observation.RasterSlit1D, ('ut','b'), ir_fast_cadence,
                           ir_fov, ir_frame_name)

        # Single 2-D IMAGE case
        elif samples == swath_width and lines == swath_length:
            if not vis_is_off:
                vis_info = (oops.observation.TimedImage, ('vt','u','b'),
                            vis_header_cadence, vis_fov, _VIS_FRAME_NAME)

            if not ir_is_off:
                if backplane_cadence is None:
                    # The IR lines follow the same stride as the VIS cadence, whether or
                    # not the VIS channel is on
                    line_cadence = oops.cadence.Metronome(tstart, length_stride,
                                                          length_stride, swath_length)
                    ir_cadence = oops.cadence.DualCadence(line_cadence, ir_fast_cadence)
                else:
                    ir_cadence = oops.cadence.ReshapedCadence(backplane_cadence,
                                                              (lines,samples))

                ir_info = (oops.observation.TimedImage, ('vslow','ufast','b'),
                           ir_cadence, ir_fov, ir_frame_name)

        else:
            raise HostFormatError(f'unsupported VIMS format in file {filepath}')

        ##################################################################################
        # Define Observation attributes
        ##################################################################################

        # Determine target and light source
        label_target = _TARGET_NAME_REPAIRS.get(label['TARGET_NAME'],
                                                label['TARGET_NAME'])
        if label_target in _TARGET_STARS:
            label_lightsource = oops.lightsource.star_lookup(label_target)
            label_target = 'NONE'
        else:
            obs_id = label['OBSERVATION_ID']
            label_lightsource = CassiniVIMS._star_from_obs_id(obs_id) or 'SUN'
            label_target = _fix_cassini_ring_target(label_target, label, tstart)

        # Create the parameter dictionaries and apply the overrides
        obs_pair = [None, None]
        detectors = ('VIS', 'IR')
        arrays = (vis_data, ir_data)
        for k, info in enumerate((vis_info, ir_info)):
            if info is not None:
                (obs_subclass, axes, cadence, fov, frame) = info
                params = {
                    'target'      : label_target,
                    'lightsource' : label_lightsource,
                    'path'        : 'CASSINI',
                    'frame'       : frame,
                    'cadence'     : cadence,
                    'fov'         : fov,
                    'calibrations': [],
                }

                # Apply standard overrides
                oops.Host._apply_overrides(params, **overrides)

                # Construct
                obs = obs_subclass(axes, **params)
                if arrays[k] is not None:
                    obs.insert_subfield('data', arrays[k])
                oops.Host._set_path_attributes(obs, image_path, label_path)

                obs.insert_subfields(subfields)
                _Cassini.insert_exposure_sclk(obs)
                obs.insert_subfield('host', 'Cassini')
                obs.insert_subfield('instrument', 'VIMS')
                obs.insert_subfield('detector', detectors[k])
                obs.insert_subfield('sampling', sampling[k])

                kernels = _Cassini.used_kernels(obs.time, 'vims', ck=using_cks,
                                                return_all_planets=False)
                obs.insert_subfield('spice_kernels', kernels)
                obs.insert_subfield('spice_to_frame', oops.Matrix3.IDENTITY)
                obs.insert_subfield('spice_frame_name', frame_names[k])
                obs.insert_subfield('spice_frame_id', _FRAME_IDS[frame_names[k]])
                obs_pair[k] = obs

        return tuple(obs_pair)

    @staticmethod
    def _load_data_and_times(data_file, header_recs, label):
        """Load the data array from the file.

        If time backplanes are present, also return an array of times in seconds TDB as
        derived from these backplanes.

        Parameters:
            data_file (FCPath): The path to the cube.
            header_recs (int): The number of records that precede the cube's data.
            label (dict): The label, as returned by :meth:`_standard_label`.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray | None]: (data, times), where:

            * `data`: The data in axis order (line, sample, band).
            * `times`: The time sampling array in (line, sample) axis order, or None if
              no time backplane is found in the file.

        Raises:
            HostFormatError: If the byte order or data type of the core or the
                suffix is not recognized or if a line of core samples does not fill a
                whole number of suffix items.
        """

        # This procedure is absurdly complicated, but it has been carefully debugged
        # against real cubes; change it only with real cubes at hand.

        qube_dict = label['SPECTRAL_QUBE']

        # Extract key parameters from the file header
        core_items   = qube_dict['CORE_ITEMS']
        core_samples = core_items[0]
        core_bands   = core_items[1]
        core_lines   = core_items[2]
        core_item_bytes = qube_dict.get('CORE_ITEM_BYTES', 2)
        core_item_type  = qube_dict.get('CORE_ITEM_TYPE', 'SUN_INTEGER')

        sample_suffix_items = qube_dict['SUFFIX_ITEMS'][0]
        band_suffix_items   = qube_dict['SUFFIX_ITEMS'][1]

        suffix_item_bytes = 4

        if sample_suffix_items:
            suffix_item_type = qube_dict.get('SAMPLE_SUFFIX_ITEM_TYPE', 'SUN_INTEGER')
        else:
            suffix_item_type = qube_dict.get('BAND_SUFFIX_ITEM_TYPE', 'SUN_INTEGER')
        if isinstance(suffix_item_type, (list, tuple)):
            suffix_item_type = suffix_item_type[0]  # all back/sideplanes are same type

        record_bytes = label['RECORD_BYTES']
        header_bytes = record_bytes * header_recs

        # Make sure we have byte-aligned values
        if (core_samples * core_item_bytes) % suffix_item_bytes != 0:
            raise HostFormatError(f'misaligned array elements in {data_file}')

        # Determine the dtype and strides for the core item array
        band_stride = (core_samples * core_item_bytes +
                       sample_suffix_items * suffix_item_bytes)

        core_items_in_line = core_samples * core_bands
        suffix_items_in_line = ((core_samples + sample_suffix_items) *
                                (core_bands   + band_suffix_items)
                                - core_items_in_line)
        line_stride = (core_items_in_line * core_item_bytes +
                       suffix_items_in_line * suffix_item_bytes)

        # Locate the cube data in the file in units of core_item_bytes
        offset = header_bytes // core_item_bytes
        size = line_stride * core_lines

        # Determine the dtype for the file core
        if 'SUN_' in core_item_type or 'MSB_' in core_item_type:
            core_dtype = '>'
        elif 'PC_' in core_item_type or 'LSB_' in core_item_type:
            core_dtype = '<'
        else:
            raise HostFormatError(f'unrecognized CORE_ITEM_TYPE {core_item_type} in '
                                  f'{data_file}')

        if 'UNSIGNED' in core_item_type:
            core_dtype += 'u'
            native_dtype = 'int'
        elif 'INTEGER' in core_item_type:
            core_dtype += 'i'
            native_dtype = 'int'
        elif 'REAL' in core_item_type:
            core_dtype += 'f'
            native_dtype = 'float'
        else:
            raise HostFormatError(f'unrecognized CORE_ITEM_TYPE {core_item_type} in '
                                  f'{data_file}')

        core_dtype += str(core_item_bytes)

        # Read the file as core dtypes
        local_path = data_file.retrieve()
        array = np.fromfile(local_path, dtype=core_dtype)

        # A cube that ends before the lines that its label describes would give an array
        # read from beyond the end of the file
        if (array.size - offset) * core_item_bytes < line_stride * core_lines:
            raise HostFormatError(f'{data_file} ends before the cube that its label '
                                  f'describes')

        # Slice away the core lines, leaving off the line suffix
        array = array[offset:offset+size]

        # Create a data array using new strides in (line, sample, band) order
        data = as_strided(array, strides=(line_stride, core_item_bytes, band_stride),
                          shape=(core_lines, core_samples, core_bands))

        # Convert core to a native 3-D array
        data = data.astype(native_dtype)

        # If there are no time backplanes, we're done
        band_suffix_name = qube_dict['BAND_SUFFIX_NAME']
        if 'SLICE_TIME_SECONDS' not in band_suffix_name:
            return (data, None)

        # Determine the dtype for the file suffix
        if 'SUN_' in suffix_item_type or 'MSB_' in suffix_item_type:
            suffix_item_dtype = '>'
        elif 'PC_' in suffix_item_type or 'LSB_' in suffix_item_type:
            suffix_item_dtype = '<'
        else:
            raise HostFormatError(f'unrecognized suffix item type {suffix_item_type} in '
                                  f'{data_file}')

        if 'UNSIGNED' in suffix_item_type:
            suffix_item_dtype += 'u'
        elif 'INTEGER' in suffix_item_type:
            suffix_item_dtype += 'i'
        elif 'REAL'    in suffix_item_type:
            suffix_item_dtype += 'f'
        else:
            raise HostFormatError(f'unrecognized suffix item type {suffix_item_type} in '
                                  f'{data_file}')

        suffix_item_dtype += str(suffix_item_bytes)

        # The offset array skips over the first (bands,samples) to begin at the memory
        # location of the first band suffix backplane
        suffix_offset = core_bands * (core_samples * core_item_bytes
                                      + sample_suffix_items * suffix_item_bytes)
        offset_array = np.frombuffer(array.data, offset=suffix_offset,
                                     dtype=suffix_item_dtype)

        # Extract the band suffix array using new strides in (backplane, line, sample)
        # order
        backplane_stride = suffix_item_bytes * (core_samples + sample_suffix_items)
        backplane = as_strided(offset_array,
                               strides=(backplane_stride, line_stride, suffix_item_bytes),
                               shape=(band_suffix_items, core_lines, core_samples))

        # Convert to spacecraft clock
        seconds = backplane[band_suffix_name.index('SLICE_TIME_SECONDS')]
        ticks = backplane[band_suffix_name.index('SLICE_TIME_TICKS')]
        sclock = seconds + ticks/15959.

        # Convert to TDB
        mask = (seconds == -8192)       # Sometimes all are -8192 except first
        if np.any(mask):
            if not np.all(mask.ravel()[1:]):
                raise HostFormatError(f'invalid embedded times in {data_file}')
            times = np.empty(sclock.shape)
            times[...] = CassiniVIMS._tdb_from_clock_seconds(sclock[0,0])

        else:
            sclock_min = sclock.min()
            tdb_min = CassiniVIMS._tdb_from_clock_seconds(sclock_min)

            sclock_max = sclock.max()
            tdb_max = CassiniVIMS._tdb_from_clock_seconds(sclock_max)

            times = tdb_min + (sclock - sclock_min) * ((tdb_max - tdb_min) /
                                                       (sclock_max - sclock_min))

        return (data, times)

    @staticmethod
    def _tdb_from_clock_seconds(sclock):
        """The time in seconds TDB of a spacecraft clock reading in decimal seconds.

        The Cassini clock count that the clock kernel converts counts the whole seconds
        and then 1/256 s ticks after the point, so "1640775127.128" is half a second
        after "1640775127.000". A time backplane gives seconds and a decimal fraction
        instead, so the whole seconds are converted as a count and the fraction is added
        in seconds.

        Parameters:
            sclock (float): The clock reading in seconds, with a decimal fraction.

        Returns:
            float: The time in seconds TDB.
        """

        # Read as ticks, the fraction would make a cube start seconds late
        whole = int(np.floor(sclock))
        return _Cassini.tdb_from_sclk(f'{whole}.000') + (float(sclock) - whole)

    @staticmethod
    def meshgrid_and_times(obs, *, oversample=6, extend=1.5):
        """A Meshgrid and time array oversampling a VIMS field of view.

        The meshgrid oversamples and extends the dimensions of the field of view of a
        VIMS observation.

        Parameters:
            obs (Observation): The VIMS observation object for which to generate a
                meshgrid and a time array.
            oversample (float, optional): The factor by which to oversample the field of
                view, in units of the full-resolution VIMS pixel size.
            extend (float, optional): Pixels by which to extend the field of view, in
                units of the oversampled pixel.

        Returns:
            tuple[Meshgrid, Scalar]: (meshgrid, time), where:

            * `meshgrid`: The oversampled :class:`~oops.Meshgrid`.
            * `time`: The time in seconds TDB at each point of the meshgrid.

        Raises:
            OopsValueError: If the channel and sampling mode of `obs` are not one of the
                combinations whose pixel size is known: IR in NORMAL, HI-RES or UNDER
                sampling, or VIS in NORMAL or HI-RES sampling.
            WrongHostError: If `obs` is not a VIMS observation.
        """

        if obs.instrument != 'VIMS':
            raise WrongHostError(f'not a VIMS observation: {obs.instrument}')

        if (obs.detector, obs.sampling) not in _SHRINKAGE:
            raise oops.OopsValueError(f'no meshgrid for a VIMS {obs.detector} '
                                      f'observation in {obs.sampling} sampling')
        (ushrink,vshrink) = _SHRINKAGE[(obs.detector, obs.sampling)]

        oversample = float(oversample)
        undersample = (ushrink, vshrink)

        ustep = ushrink / oversample
        vstep = vshrink / oversample

        origin = (-extend * ustep, -extend * vstep)

        limit = (obs.fov.uv_shape.vals[0] + extend * ustep,
                 obs.fov.uv_shape.vals[1] + extend * vstep)

        meshgrid = oops.Meshgrid.for_fov(obs.fov, origin, undersample, oversample, limit,
                                         swap=True)

        time = obs.uvt(obs.fov.nearest_uv(meshgrid.uv).swapxy())[1]

        return (meshgrid, time)

    _OBS_CODE_CLEANUP = re.compile(r'(?:UR|)(.*?)(?:CAL|OCCA?B?)$')

    @staticmethod
    def _star_from_obs_id(obs_id):
        """The StarSource from a Cassini Observation ID; None otherwise.

        If the star is identified by a different name in the OBSERVATION ID, add this as
        an `alt_name`.
        """

        # Extract the code, strip "UR", "OCC", etc.
        obs_code = _cassini_obs_id_code(obs_id)
        match = CassiniVIMS._OBS_CODE_CLEANUP.match(obs_code)
        if not match:
            return None
        obs_code = match.group(1)

        # Apply repairs for known issues
        repaired = _OBS_CODE_REPAIRS.get(obs_code, obs_code)
        if isinstance(repaired, tuple):
            star_code, alt_name = repaired
        else:
            star_code, alt_name = (repaired, '')

        # Construct the StarSource if possible
        try:
            star = oops.lightsource.star_lookup(star_code)
        except KeyError:
            return None

        # Add an alternative name if any
        if alt_name:
            star.add_name(alt_name)

        return star

    ######################################################################################
    # Detectors
    ######################################################################################

    @classmethod
    def _correct_label_text(cls, text, filepath):
        """The text of a PDS3 label of a VIMS cube, with its known defects corrected.

        Two defects of the archive's labels, each of which the "strict" parser refuses,
        are corrected: an unquoted N/A inside a set, as in GAIN_MODE_ID = (N/A, LOW),
        which is quoted; and a comment that opens on the line of a value and closes on
        the next line, whose two lines are joined. A label without these defects is
        returned unchanged.

        Parameters:
            text (str): The text of the label, with <LF> line terminators.
            filepath (FCPath): The path to the label.

        Returns:
            str: The corrected text.
        """

        for (pattern, replacement) in _LABEL_CORRECTIONS:
            text = re.sub(pattern, replacement, text)
        return text

    @staticmethod
    def _detect_in_pds3(label):
        """True if the given parsed PDS3 label describes data from Cassini VIMS.

        An ISIS cube's label holds the identifying keywords inside its QUBE object rather
        than at the top level, so both places are checked.

        Parameters:
            label (Pds3Label | dict): A parsed PDS3 label.

        Returns:
            bool: True if `label` describes Cassini VIMS data.
        """

        # Every registered host sees every label, and another mission's label may give a
        # set of names, or a QUBE that is not an object
        qube = label.get('QUBE')
        for dict_ in (label, qube if isinstance(qube, dict) else {}):
            host = dict_.get('INSTRUMENT_HOST_NAME', '')
            instrument = dict_.get('INSTRUMENT_ID', '')
            if (isinstance(host, str) and host.startswith('CASSINI')
                    and isinstance(instrument, str) and instrument.startswith('VIMS')):
                return True
        return False

    @staticmethod
    def _detect_in_index(label):
        """Whether the given index label describes Cassini VIMS data.

        Parameters:
            label (Pds3Label): The parsed PDS3 label of an index file.

        Returns:
            bool | None: True if the label's INSTRUMENT_HOST_ID is "CO" and its
            INSTRUMENT_ID is "VIMS"; otherwise None, meaning the host must be inferred
            from the index rows.
        """

        if (label.get('INSTRUMENT_HOST_ID', '') == 'CO'
                and label.get('INSTRUMENT_ID', '') == 'VIMS'):
            return True
        return None

    @staticmethod
    def _detect_in_row(row_dict):
        """Whether the given row of an index file refers to Cassini VIMS data.

        Parameters:
            row_dict (dict): The content of one row of an index file.

        Returns:
            bool: True if the row's VOLUME_ID names a Cassini VIMS volume, such as
            "COVIMS_0040"; False otherwise.
        """

        # Every host that the index label cannot identify sees the first row, and another
        # mission's row, or rows that a caller gives, may hold values that are not strings
        volume_id = row_dict.get('VOLUME_ID', '')
        return isinstance(volume_id, str) and volume_id.startswith('COVIMS_')

    ######################################################################################
    # Initialization
    ######################################################################################

    @staticmethod
    def initialize(*, ck='reconstructed', planets=None, asof=None, spk='reconstructed',
                   gapfill=True, mst_pck=True, irregulars=True):
        """Initialize key information about the VIMS instrument.

        Optional. Call it before the first :meth:`~from_file` or :meth:`~from_index` to
        override the kernel defaults. Once it has run, explicitly or implicitly, later
        calls are ignored.

        Parameters:
            ck (str, optional): The set of C kernels to load, 'reconstructed' or
                'predicted' (case-insensitive); 'none' to load no C kernels automatically,
                leaving their handling to the caller. 'reconstructed' also loads the
                reconstructed C kernels of the Jupiter flyby and the cruise C kernels,
                which the reconstructed kernels take precedence over where both cover a
                time.
            planets (int | list[int], optional): The planets to
                define, as for :meth:`~oops.Body.define_solar_system`. None or 0 means
                all. Saturn (6) is always defined, because the spacecraft path is defined
                from Saturn's, so a number or a list without 6, an empty list included,
                gets 6 added; the list given is not changed.
            asof (str, optional): Only use SPICE kernels released on or before
                this date; None to ignore. A kind of kernel of which none was
                released by the date is selected as without a date. The date also
                chooses the instrument kernel that the host reads and furnishes.
            spk (str, optional): The set of SP kernels to load, 'reconstructed' or
                'predicted' (case-insensitive); 'none' to load no SP kernels
                automatically, leaving their handling to the caller.
            gapfill (bool, optional): True to include gapfill CKs. False otherwise.
            mst_pck (bool, optional): True to include MST PCKs, which update the rotation
                models for some of the small moons.
            irregulars (bool, optional): True to include the irregular satellites; False
                otherwise.
        """

        # Quick exit after first call
        if CassiniVIMS._initialized:
            return

        _Cassini.initialize(ck=ck, planets=planets, asof=asof, spk=spk, gapfill=gapfill,
                            mst_pck=mst_pck, irregulars=irregulars)
        _Cassini.load_instruments(asof=asof)

        # Furnish the instrument kernel; the host reads nothing from it
        _Cassini.spice_instrument_kernel('VIMS', asof=asof)
        CassiniVIMS._initialized = True

    @staticmethod
    def _define_frames():
        """Register the SPICE frames of the VIS and IR channels and the IR solar port.

        Built lazily (and only once) so that observations using a custom frame never
        construct or depend on the SPICE frames.
        """

        # Each frame is tested against the Frame registry, because registering a second
        # frame under an existing ID renames it rather than failing.
        for frame_id in (_VIS_FRAME_NAME, _IR_FRAME_NAME, _IR_SOL_FRAME_NAME):
            if not oops.Frame.frame_id_exists(frame_id):
                oops.frame.SpiceFrame(frame_id, frame_id=frame_id)

    @staticmethod
    def _reset():
        """Reset the internal Cassini VIMS parameters.

        Can be useful for debugging.
        """

        CassiniVIMS._initialized = False
        _Cassini.reset()


CassiniVIMS._register()

##########################################################################################
