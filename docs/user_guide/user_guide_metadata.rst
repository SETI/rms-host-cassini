=======================
Metadata and Subfields
=======================

The labels
==========

ISS
    An ISS product describes itself twice. The *PDS3 label* is the detached ``.LBL``
    file beside the image. The *VICAR header* is the label at the start of the image
    file itself. The two were written at different times and do not always agree, and
    each holds values that the other lacks. The host takes its metadata from whichever
    of the two it read (see :doc:`user_guide_files`): from the VICAR header alone when
    given the image file, from the PDS3 label alone in an astrometry read of the label,
    and from both when given the label otherwise.

UVIS
    A UVIS product has one label, the detached PDS3 label, and the host takes its
    metadata from it.

VIMS
    A VIMS cube file holds a label of its own, and a detached PDS3 label lies beside it.
    The host takes its metadata from the one label it read: the cube's own label when
    given the cube, and the detached label when given that.

The mission phase
=================

For ISS, UVIS, and VIMS, and for observations made from a file as well as from an index,
``MISSION_PHASE_NAME`` in ``dict`` is the mission phase of the observation's start time,
whatever the label, the header, or the index gives. The phase is the first range in the
table below that contains the start time. Each range includes its start and excludes its
end, both at 00:00 UTC on the given day of the year, and each encounter day comes before
the period that surrounds it, so that every time has one phase. If no range
contains the start time, ``dict`` has no ``MISSION_PHASE_NAME``. ``label_dict`` and
``header_dict`` give the value as the file writes it.

.. list-table::
   :header-rows: 1

   * - Name
     - From
     - To
   * - VENUS 1 ENCOUNTER
     - 1998-116
     - 1998-117
   * - VENUS 2 ENCOUNTER
     - 1999-175
     - 1999-176
   * - EARTH ENCOUNTER
     - 1999-230
     - 1999-231
   * - JUPITER ENCOUNTER
     - 2000-365
     - 2000-366
   * - PHOEBE ENCOUNTER
     - 2004-163
     - 2004-164
   * - SATURN ORBIT INSERTION
     - 2004-183
     - 2004-184
   * - TITAN A ENCOUNTER
     - 2004-300
     - 2004-301
   * - TITAN B ENCOUNTER
     - 2004-348
     - 2004-349
   * - INTERPLANETARY CRUISE
     - 1997-001
     - 1999-312
   * - OUTER CRUISE
     - 1999-312
     - 2002-189
   * - SCIENCE CRUISE
     - 2002-189
     - 2004-012
   * - APPROACH SCIENCE
     - 2004-012
     - 2004-163
   * - TOUR PRE-HUYGENS
     - 2004-163
     - 2004-359
   * - HUYGENS PROBE SEPARATION
     - 2004-359
     - 2004-360
   * - HUYGENS DESCENT
     - 2004-360
     - 2005-014
   * - TITAN C HUYGENS
     - 2005-014
     - 2005-015
   * - TOUR (PRIME MISSION)
     - 2005-015
     - 2008-183
   * - EQUINOX MISSION (XM)
     - 2008-183
     - 2010-273
   * - SOLSTICE MISSION (XXM)
     - 2010-273
     - 2020-001

For ISS, the start time is the start of the exposure.

Merging the two ISS labels
==========================

The host first writes the VICAR header's values in the forms and types that the PDS3
labels give them: ``IMAGE_NUMBER`` as text, ``IMAGE_OBSERVATION_TYPE`` as a set, a
single ``OPTICS_TEMPERATURE``, the front temperature, as the pair of it and None. The
VICAR headers of the first 1250 images of the cruise use older keywords, which the host
renames to the keywords of their labels (see :doc:`user_guide_appendix_cruise`).

Where only one label gives an item, its value is used. Where both give it, the item
always takes its value from the same label, for every image, whether or not the two
agree:

.. list-table::
   :header-rows: 1

   * - Items
     - Source
     - Why
   * - ``BIAS_STRIP_MEAN``, ``DARK_STRIP_MEAN``, ``DETECTOR_TEMPERATURE``,
       ``EXPECTED_MAXIMUM``, ``FILTER_TEMPERATURE``, ``INST_CMPRS_RATE``,
       ``INST_CMPRS_RATIO``, ``INSTRUMENT_DATA_RATE``, and
       ``SENSOR_HEAD_ELEC_TEMPERATURE``
     - PDS3 label
     - The two differ only in rounding. The label prints each value to six decimal
       places, and the header to six significant digits.
   * - ``OPTICS_TEMPERATURE``
     - PDS3 label
     - The label gives the front and the back temperatures, as PDS3 defines the item.
       The headers of the early cruise images give the front temperature alone.
   * - ``DATA_SET_ID``, ``MISSION_NAME``, and ``INSTRUMENT_NAME``
     - PDS3 label
     - The early cruise headers carry an older data set name and the mission name
       ``CASSINI``, where the PDS catalog gives the label's. The label spells the
       camera's name as the instrument catalog does.
   * - ``PRODUCT_CREATION_TIME`` and ``DESCRIPTION``
     - PDS3 label
     - The header of a calibrated image keeps the creation time and the description of
       the raw image, while the label gives those of the calibrated image. The raw
       description stays in ``header_dict``.
   * - ``EARTH_RECEIVED_START_TIME`` and ``EARTH_RECEIVED_STOP_TIME``
     - PDS3 label
     - The two differ by a millisecond, and nothing shows which is right.
   * - ``METHOD_DESC``
     - VICAR header
     - The labels replace each semicolon and comma with a space and each ``@`` with a
       line break.
   * - Every other item
     - PDS3 label
     - The label is the archive's curated description of the product.

If the chosen label lacks a value for an item, the other label's value is used. The
merged metadata hold the label's items first, in the label's order, and then the
header's other items, in the header's order.

The standard form of a VIMS label
=================================

The two VIMS labels describe a cube in different ways, and the host writes either one
in a standard form before it uses it:

- The cube's own label holds most items inside its ``QUBE`` object. The host also gives
  every item of that object that does not describe the structure of the cube at the top
  level, gives the object under the name ``SPECTRAL_QUBE`` as well, and gives
  ``PACKING`` under the name ``PACKING_FLAG`` as well.
- The detached label describes the cube in a ``SPECTRAL_QUBE`` object and refers to
  format files for the description of the core, the suffixes, and the bands. The host
  adds the items of those format files, the core and suffix items to the object and the
  ``BAND_BIN`` group to the top level, and gives the object under the name ``QUBE`` as
  well.

Corrections to label text
=========================

Each host corrects the known defects of its product labels before it parses them, so
that every current label parses with the strict method. The ISS host makes six
corrections, the UVIS host one, and the VIMS host two, each of which changes only the
text that has the defect. :doc:`user_guide_appendix_labels` lists them. The labels of an
index and of its supplement are parsed as they are written.

Missing values
==============

A value missing from every label read is left out of ``dict`` and of the subfields that
come from it, and nothing takes its place, neither None nor a placeholder. These count
as missing:

- the placeholders ``UNK``, ``UNKNOWN``, ``N/A``, ``NULL``, ``NOT APPLICABLE``, ``---``,
  and an empty string, compared in any case and without surrounding blanks;
- -999 in the ISS items whose real values can never be -999: ``DETECTOR_TEMPERATURE``,
  ``FILTER_TEMPERATURE``, ``INSTRUMENT_DATA_RATE``, ``INST_CMPRS_RATE``,
  ``INST_CMPRS_RATIO``, ``OPTICS_TEMPERATURE``, and ``SENSOR_HEAD_ELEC_TEMPERATURE``;
- a list, tuple, or set whose elements all count as missing.

In a list with some missing elements among others, each missing element becomes None,
because the position of each element carries meaning, as in the two filters of
``FILTER_NAME``. The same rules hold inside each object of a label. The missing values
stay in ``label_dict`` and ``header_dict``, which hold the labels as they were read. The
``dict`` of an index row holds the row as the tables give it (see
:doc:`user_guide_index`).

The dictionaries
================

``dict``
    The metadata, without the values that count as missing. For ISS, the merged
    metadata: every item of either label read, under the PDS3 name. For UVIS, the PDS3
    label. For VIMS, the label read, in the standard form.

``label_dict``
    The detached PDS3 label as its parser gives it, as a dictionary, present only when
    that label was read. It includes the extra keys that the parser adds beside a
    keyword, such as ``START_TIME_fmt``, the time as the label writes it.

``header_dict``
    The VICAR header of an ISS image as its parser gives it, as a dictionary, present
    only when the image file was read. A keyword that occurs more than once, such as the
    ``TASK`` of each step of the processing history, keeps its first value. For VIMS,
    the cube's own label as its parser gives it, present only when the input is the
    cube.

Every date and time is the text that the label or the header writes, character for
character, in ``dict``, ``label_dict``, and ``header_dict`` alike, inside each object
and list too, such as ``2005-016T13:01:59.864`` in a label, ``2005-016T13:01:59.864Z``
in a VICAR header, or the date ``2011-262``. The keys that the label parser adds beside
each time stay as it gives them: ``_fmt``, the parser's own formatting of the time, and
``_day`` and ``_sec``, the number of days since 2000 January 1 and the seconds into that
day.

The times of an observation come from this text at its full precision, however many
decimals of the second it has.

Subfields
=========

Besides ``dict``, ``label_dict``, ``header_dict``, and ``data``, an observation read
from a file has these subfields. A subfield whose item is missing from every label read
is absent.

.. list-table::
   :header-rows: 1

   * - Subfield
     - Contents
   * - ``host``, ``instrument``
     - ``"Cassini"``, and ``"ISS"``, ``"UVIS"``, or ``"VIMS"``.
   * - ``detector``
     - The camera, ``"NAC"`` or ``"WAC"``; the UVIS detector, ``"EUV"``, ``"FUV"``,
       ``"HSP"``, or ``"HDAC"``; or the VIMS channel, ``"VIS"`` or ``"IR"``.
   * - ``label_target``, ``observation_id``
     - ``TARGET_NAME`` and ``OBSERVATION_ID`` as the label gives them.
   * - ``spacecraft_clock_start_count``, ``spacecraft_clock_stop_count``
     - ``SPACECRAFT_CLOCK_START_COUNT`` and ``SPACECRAFT_CLOCK_STOP_COUNT``, described
       below.
   * - ``exposure_start_sclk``, ``exposure_midtime_sclk``, ``exposure_end_sclk``
     - The spacecraft clock at the observation's start, middle, and end, described below.
   * - ``spice_kernels``
     - The basenames of the furnished SPICE kernels that apply to the observation: those
       of the spacecraft and the instrument, and of the planet and its moons (see
       :doc:`user_guide_geometry`). C kernels are left out when a ``frame`` override gives
       the pointing.
   * - ``spice_frame_name``, ``spice_frame_id``, ``spice_to_frame``
     - The SPICE frame of the instrument, listed below, and the rotation from that
       frame to the observation's frame: 180° about the boresight for ISS, and the
       identity matrix for UVIS and VIMS (see :doc:`user_guide_geometry`).
   * - ``ck_object_id``, ``ck_sclk_id``, ``spice_frame_is_frozen``
     - -82000, -82, and False (see :doc:`user_guide_geometry`).
   * - ``filepath``, ``basename``, ``image_url``, ``image_abspath``, ``label_url``,
       ``label_abspath``
     - The data file and the detached PDS3 label (see :doc:`user_guide_files`).

An ISS Snapshot also has these:

.. list-table::
   :header-rows: 1

   * - Subfield
     - Contents
   * - ``sampling``
     - ``INSTRUMENT_MODE_ID``: ``"FULL"``, ``"SUM2"``, or ``"SUM4"``.
   * - ``texp``
     - The exposure in seconds.
   * - ``filter1``, ``filter2``, ``filter``
     - The two filters of ``FILTER_NAME``, such as ``"CL1"`` and ``"GRN"``, and their
       combination. A clear filter, ``CL1`` or ``CL2``, is left out of the combination,
       so it is ``"CLEAR"`` for two clear filters and the other filter's name for one,
       and otherwise the two names joined by ``+`` in alphabetical order. The three are
       absent when either filter is missing.
   * - ``gain_mode``
     - 0, 1, 2, or 3, for a ``GAIN_MODE_ID`` of 215, 95, 29, or 12 electrons per DN.
   * - ``spice_frame_name``, ``spice_frame_id``
     - ``CASSINI_ISS_NAC`` (-82360) or ``CASSINI_ISS_WAC`` (-82361).

A UVIS observation also has these:

.. list-table::
   :header-rows: 1

   * - Subfield
     - Contents
   * - ``product_type``
     - ``"QUBE"``, ``"TIME_SERIES"``, or ``"SPECTRUM"``.
   * - ``sampling``
     - ``SLIT_STATE``, such as ``"LOW_RESOLUTION"``, except for a series.
   * - ``line_window``, ``band_window``
     - The window of a cube or a spectrum, each as the first line or band and one past
       the last, such as ``(1, 64)`` for lines 1 through 63; None for a series.
   * - ``line_bin``, ``band_bin``
     - The binning of the window; None for a series. With ``enclose=True``, the smallest
       binning of the windows, which the observation does not apply.
   * - ``samples``
     - The number of samples; 1 for a spectrum.
   * - ``spice_frame_name``, ``spice_frame_id``
     - ``CASSINI_UVIS_FUV`` (-82840), ``CASSINI_UVIS_EUV`` (-82842), ``CASSINI_UVIS_HSP``
       (-82844), or ``CASSINI_UVIS_HDAC`` (-82845).

A VIMS observation also has these:

.. list-table::
   :header-rows: 1

   * - Subfield
     - Contents
   * - ``sampling``
     - The channel's ``SAMPLING_MODE_ID``, such as ``"NORMAL"`` or ``"HI-RES"``.
   * - ``spice_frame_name``, ``spice_frame_id``
     - ``CASSINI_VIMS_V`` (-82370), ``CASSINI_VIMS_IR`` (-82371), or
       ``CASSINI_VIMS_IR_SOL`` (-82372).

The spacecraft clock counts
===========================

A count of the Cassini spacecraft clock is written as whole seconds, a point, and ticks
of 1/256 s, such as ``1454725799.122``, so that ``.128`` is half a second. An ISS
Snapshot gives its counts at the start and the end of the exposure as the
``spacecraft_clock_start_count`` and ``spacecraft_clock_stop_count`` subfields, as the
PDS3 label or the VICAR header writes them. A UVIS or VIMS observation gives the counts
of its product, as its label or index row writes them, such as ``1/1483232491.160``
with the partition of the clock first. The VIS and IR observations of a VIMS cube both
give the counts of the cube, which mark the opening and the closing of the IR shutter,
so for the VIS observation they need not be the start and the end of its exposures. The host computes the counts of the early
cruise images, whose labels give a wrong start count (see
:doc:`user_guide_appendix_cruise`).

The spacecraft clock of the exposure
====================================

``exposure_start_sclk``, ``exposure_midtime_sclk``, and ``exposure_end_sclk`` are the
spacecraft clock at the observation's start, middle, and end, at its times as built, from
its :attr:`~oops.Observation.time` and :attr:`~oops.Observation.midtime`, after any
``cadence`` or ``timeshift`` override. For an ISS Snapshot these are the start, the
middle, and the end of its one exposure; a UVIS or VIMS observation can hold many
exposures separated by delays, so that its middle can fall between two of them. Each is
the text that cspyce's ``sce2s`` gives for that time in seconds TDB with the Cassini
spacecraft clock, -82, unchanged and with its partition, such as ``1/1467332655.026``.
These three, not the label's counts, mark the exposure. The label's counts need not mark
it, as for the VIS observation of a VIMS cube.

A subfield is absent when the clock kernel does not cover its time, that is, when the
time falls outside every partition of the clock, and each of the three is decided on its
own. If no clock kernel is furnished, building the observation raises SPICE's
``KERNELVARNOTFOUND`` error: a :exc:`KeyError` under cspyce's default error action, or a
:exc:`RuntimeError` under its ``RUNTIME`` action. An observation from an index row has
the same three subfields, for its own exposure (see :doc:`user_guide_index`). These
subfields are optional for a caller: the host of a mission without a spacecraft clock
gives none of them.
