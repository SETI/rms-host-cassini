==================================
Appendix: Early Cruise ISS Images
==================================

The first 1250 images of the cruise, from ``W1294561143_1`` of 1999 January 9 to
``N1343357427_1`` of 2000 July 27, have VICAR headers that predate the PDS3 keywords,
and labels that give a wrong start count of the spacecraft clock. The host makes the
metadata of these images match the rest. The next image, ``N1347928997_3`` of 2000
September 18, gives both of its clock counts correctly.

The VICAR headers
=================

The headers of these images give no ``INSTRUMENT_HOST_NAME``, and the host recognizes
them from their ``MISSION_NAME`` of ``CASSINI`` and their ``INSTRUMENT_ID``, which
begins with ``ISS``. The host gives their values the names and spellings that the PDS3
labels of the same images give them:

.. list-table::
   :header-rows: 1

   * - VICAR header
     - PDS3 name
   * - ``BIAS``
     - ``BIAS_STRIP_MEAN``
   * - ``CALIB_LAMP_STATE_FLAG``
     - ``CALIBRATION_LAMP_STATE_FLAG``
   * - ``COMPRESSION_RATIO``
     - ``INST_CMPRS_RATIO``
   * - ``CONVERSION_TYPE``
     - ``DATA_CONVERSION_TYPE``
   * - ``ENCODING_TYPE``
     - ``INST_CMPRS_TYPE``
   * - ``EXTENDED_PIXEL_VALUE``
     - ``DARK_STRIP_MEAN``
   * - ``SENSOR_HEAD_ELEC_TEMP``
     - ``SENSOR_HEAD_ELEC_TEMPERATURE``
   * - ``SHUTTER_MODE_ID``, ``ENABLED`` or ``DISABLED``
     - ``SHUTTER_STATE_ID``
   * - ``SHUTTER_EVENT_TYPE``, ``NACONLY``, ``WACONLY``, or ``BOTSIM``
     - ``SHUTTER_MODE_ID``
   * - ``FILTER1_NAME`` and ``FILTER2_NAME``
     - ``FILTER_NAME``, the pair of the two
   * - ``INSTRUMENT_ID``, ``ISSNA`` or ``ISSWA``
     - ``INSTRUMENT_NAME``, ``IMAGING SCIENCE SUBSYSTEM NARROW ANGLE`` or
       ``IMAGING SCIENCE SUBSYSTEM WIDE ANGLE``, beside ``INSTRUMENT_ID``
   * - ``IMAGE_TIME``
     - ``START_TIME`` and ``STOP_TIME``, beside ``IMAGE_TIME``

The host also gives each of them the ``INSTRUMENT_HOST_NAME`` ``CASSINI ORBITER``, and
spells ``GAIN_MODE_ID`` in full, such as ``12 ELECTRONS PER DN`` for ``12 e/DN``. The
headers write their times without a final ``Z``, and the host gives them as written,
as it does every other time (see :doc:`user_guide_metadata`). A ``COMPRESSION_RATIO`` of
-999 in these headers counts as missing.

Where the header and the label of one of these images disagree, the rules of
:doc:`user_guide_metadata` apply as for every image. The label gives the front and back
optics temperatures, where the header gives the front temperature alone. Every one of
these labels gives ``SCIENCE CRUISE`` as ``MISSION_PHASE_NAME``, which stays in
``label_dict``, while ``dict`` gives the phase of the image's start time (see
:doc:`user_guide_metadata`).

The clock counts
================

The labels of these images give a start count that is the stop count less the exposure
in milliseconds counted as seconds, and their headers give no start count. For
``N1294562709_1``, whose exposure is 820 ms, the label gives the stop count
``1294562709.000`` and the start count ``1294561889.000``.

The host therefore computes both counts for every image whose ``IMAGE_NUMBER`` is no
later than ``1343357427``, whether it reads the label, the header, or both:

- The stop count is ``IMAGE_NUMBER``, the whole seconds of the clock at the close of the
  shutter, followed by ``.000``, as the labels write it.
- With the shutter disabled, the start count is the stop count. Otherwise it is the
  count that the Cassini spacecraft clock kernel gives for the time
  ``EXPOSURE_DURATION`` milliseconds before the stop count.

The computed counts are in ``dict`` and in the ``spacecraft_clock_start_count`` and
``spacecraft_clock_stop_count`` subfields, and the label's counts stay in
``label_dict``. A row of an index gives the counts that the table writes, which are the
labels' counts.

The time of an exposure
=======================

The time of an image comes from ``IMAGE_TIME`` and ``START_TIME``, never from the clock
counts (see :doc:`user_guide_geometry`). With the shutter enabled, the exposure ends at
``IMAGE_TIME``. In these images with the shutter enabled, such as ``W1294561143_1``,
the label can give a ``START_TIME`` equal to ``IMAGE_TIME``, which the host does not
use for them.
