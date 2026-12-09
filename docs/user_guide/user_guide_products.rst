==================
Supported Products
==================

Instruments
===========

The package has one host for each of three instruments of the Cassini orbiter:

:class:`~host_cassini.oops.iss.CassiniISS`
    The Imaging Science Subsystem (ISS), whose narrow angle camera (NAC) and wide angle
    camera (WAC) took images of 1024 by 1024 pixels. The host reads the images of the
    PDS3 volumes COISS_1001 through COISS_1009, of the cruise and the Jupiter flyby, and
    COISS_2001 through COISS_2116, of the Saturn tour, and the calibrated versions of
    these images that the Ring-Moon Systems Node distributes.

:class:`~host_cassini.oops.uvis.CassiniUVIS`
    The Ultraviolet Imaging Spectrograph (UVIS). The host reads the products of the PDS3
    volumes of the COUVIS_0xxx series, such as COUVIS_0001.

:class:`~host_cassini.oops.vims.CassiniVIMS`
    The Visual and Infrared Mapping Spectrometer (VIMS). The host reads the cubes of the
    PDS3 volumes of the COVIMS_0xxx series, such as COVIMS_0001.

Each host reads the current version of each volume.

ISS images
==========

Products
--------

Each raw image is a VICAR file, such as ``N1454725799_1.IMG``, with a detached PDS3
label beside it, such as ``N1454725799_1.LBL``. A calibrated image is the same pair with
``_CALIB`` added to each name, such as ``N1454725799_1_CALIB.IMG``. The VICAR file holds
a header of its own, so a product carries two labels. :doc:`user_guide_metadata`
describes how the host combines them.

Every image becomes an OOPS :class:`~oops.observation.Snapshot`, with the image in its
``data`` subfield and the image's lines and samples as its *v* and *u* axes. The array
is the image exactly as the VICAR file stores it, and an astrometry read leaves it
unread.

Sampling modes and fields of view
---------------------------------

The camera, NAC or WAC, comes from ``INSTRUMENT_NAME``, and the field of view from the
camera and ``INSTRUMENT_MODE_ID``. An image in ``FULL`` mode has the camera's field of
view of 1024 by 1024 pixels. In ``SUM2`` mode each pixel sums a block of 2 by 2 pixels of
the CCD, so the field of view is 512 by 512 pixels, and in ``SUM4`` mode it is 256 by
256 pixels.

The ``fast_distortion`` option chooses how the field of view models the camera's
distortion:

``True``
    The default. A polynomial from the geometric calibration of the cameras (W. M. Owen
    Jr., *Cassini ISS Geometric Calibration of April 2003*, JPL IOM 312.E-2003)
    converts angles to pixels, and a second, precomputed polynomial converts pixels back
    to angles.

``False``
    The same polynomial, inverted numerically where the inverse is needed.

``None``
    A field of view without distortion, whose pixel size comes from the angular size of
    the camera in the instrument kernel.

UVIS products
=============

Products
--------

UVIS has two spectrographs, EUV and FUV, each with a detector of 1024 spectral bands by
64 spatial lines along its slit, the High Speed Photometer (HSP), and the Hydrogen
Deuterium Absorption Cell (HDAC). Each product is a data file, such as
``EUV2005_001_00_35.DAT``, with a detached PDS3 label beside it, such as
``EUV2005_001_00_35.LBL``. The first letters of ``PRODUCT_ID`` give the detector.

The label describes the data as one of three objects, and each becomes an OOPS
observation:

``QUBE``
    A spectral image of EUV or FUV: a series of samples, each an integration of the
    detector's bands and lines. A cube of 64 lines becomes a
    :class:`~oops.observation.TimedImage` whose axes are the line, the sample, and the
    band. A cube whose lines were summed on board into one becomes a
    :class:`~oops.observation.Pixel` whose axes are the sample and the band.

``TIME_SERIES``
    A series of counts of HSP or HDAC, which becomes a :class:`~oops.observation.Pixel`
    whose one axis is the sample.

``SPECTRUM``
    One integration of EUV or FUV, which becomes a :class:`~oops.observation.Pixel`
    whose one axis is the band.

The ``data`` subfield holds the values of the data file, except in an astrometry read,
which leaves the data file unread.

Windows and binning
-------------------

A cube or a spectrum covers a window of the detector: a range of lines and a range of
bands, each of which can be binned, so that each value combines several lines or several
bands. The label of a cube can give several windows, each with its own ranges and
binning. The host gives one observation for each window, as a tuple, and the option
``enclose=True`` gives one observation instead, which covers the smallest window that
encloses them all and applies no binning. The dimensions of each observation, and of its
``data`` array, are those of its window after binning.

For example, a cube whose window covers lines 1 through 63, binned by 21, and all 1024
bands, binned by 32, with 4 samples, gives a :class:`~oops.observation.TimedImage` of 3
lines, 4 samples, and 32 bands.

Fields of view
--------------

Every field of view is flat, and its angular size comes from the instrument kernel.
Each of EUV and FUV has a field of view for each position of its slit, from
``SLIT_STATE``: ``HIGH_RESOLUTION``, ``LOW_RESOLUTION``, or ``OCCULTATION``. A cube of 64
lines and a spectrum divide the length of the slit into 64 pixels, and the line window
keeps the pixels of the lines in the window, combined by the line binning. A cube of one
line covers the whole slit with one pixel, and HSP and HDAC each have a field of view of
one pixel. The band window and the band binning do not change the field of view.

VIMS cubes
==========

Products
--------

VIMS has two channels, VIS, with 96 bands from 0.35 to 1.05 micrometers, and IR, with 256
bands from 0.86 to 5.1 micrometers. Each cube is an ISIS cube file, such as
``v1514910706_1.qub``, which holds a label of its own, with a detached PDS3 label beside
it, such as ``v1514910706_1.lbl``. A cube holds both channels, 352 bands, or one channel
alone: the 256 IR bands, as a few early cubes do, or the 96 VIS bands.

Every cube becomes a pair of OOPS observations, one for each channel, VIS first and IR
second. A channel whose ``POWER_STATE_FLAG`` is ``OFF`` is None in the pair. The kind of
observation depends on the swath of the cube, ``SWATH_WIDTH`` by ``SWATH_LENGTH``
pixels:

- An image, whose samples and lines are the swath, becomes a
  :class:`~oops.observation.TimedImage` for each channel, with axes for the line, the
  sample, and the band.
- A single line, whose swath is one line long, becomes a
  :class:`~oops.observation.Slit1D` for VIS and a :class:`~oops.observation.RasterSlit1D`
  for IR, with axes for the sample and the band.
- A swath of one pixel, as in the ``POINT`` and ``OCCULTATION`` modes, becomes a
  :class:`~oops.observation.Pixel` for each channel, with axes for the time and the
  band, one time step for each sample of each line.

A cube that holds several frames of one line each is read as one frame with a line for
each of them. :doc:`user_guide_appendix_vims_timing` describes the timing of each kind.

The ``data`` subfield of each observation holds that channel's part of the cube, except
in an astrometry read: an array of lines, samples, and bands for an image, of samples
and bands for a single line, and of time steps and bands for a single pixel.

Channels and fields of view
---------------------------

Every field of view is flat, as large as the swath. An IR pixel is 0.495 milliradians
wide, and a VIS pixel 0.506 milliradians, or smaller by a factor of 2.99 in the VIS
channel's ``HI-RES`` sampling mode. The IR field of view keeps its pixel size in every
sampling mode. The position of the swath within the instrument's field of view comes from
``X_OFFSET`` and ``Z_OFFSET``. The ``sampling`` subfield of each observation gives the
channel's sampling mode, such as ``NORMAL`` or ``HI-RES``.

Calibration
===========

None of the hosts attaches a calibration, so the ``calibrations`` subfield of every
observation is an empty list unless the ``calibrations`` override supplies one.
