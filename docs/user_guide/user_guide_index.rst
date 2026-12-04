====================
Reading a PDS3 Index
====================

The ``from_index`` method of each host makes the observations of every row of a PDS3
index. It reads only the index tables and leaves the products unopened, which makes it
much faster than opening a volume's products one at a time.

It returns an iterator, which gives the observations row by row, in the order of the
index: a :class:`~oops.observation.Snapshot` for each row of an ISS index, an
observation for each row of a UVIS index, and the pair of observations, VIS first and IR
second, for each row of a VIMS index. The call itself checks the arguments and reads the
PDS3 labels of the index and its supplement, so a wrong argument or a label that cannot
be read raises an error at once. The rows are read as the iteration proceeds, 100 at a
time, and each row's observations are built when the iteration reaches that row. An
error in a row is raised when the iteration reaches it, after the rows before it have
been given, and the iteration ends there. A caller that needs ``len()`` or indexing
passes the iterator to ``list()``:

.. code-block:: python

   from host_cassini import CassiniISS

   index = 'metadata/COISS_2xxx/COISS_2001/COISS_2001_index.lbl'
   for snapshot in CassiniISS.from_index(index):
       print(snapshot.basename, snapshot.time)

   snapshots = list(CassiniISS.from_index(index))

The index and its supplement
============================

The Ring-Moon Systems Node publishes a metadata tree with a PDS3 index for each volume,
such as ``COISS_2001_index.lbl``, with one row per product. For UVIS and VIMS the tree
also has a supplemental index, such as ``COUVIS_0001_supplemental_index.lbl``, whose
rows give further values for the same products. Each row of a supplement is merged into
the row of the index for the same product; where both tables give a column, the merged
row has the index's value. The ``supplement`` argument chooses the supplemental index.

ISS
---

An ISS index has no supplement, so by default the host reads the index alone. The
``supplement`` argument works this way:

- By default, the host reads the file beside the index whose name has
  ``_supplemental_index`` in place of ``_index``, in upper or lower case, if that file
  exists, and otherwise the index alone.
- A path or URL reads that file as the supplement, in any directory. It must exist.
- None reads the index alone.

The rows of a supplement given this way are paired by position: each index row is
merged with the supplement row in the same place. The two rows must give the same file,
in their ``VOLUME_ID`` and ``FILE_SPECIFICATION_NAME``, and the same value in every other
column that both tables have, two texts being the same when either one contains the
other, in any case.

UVIS and VIMS
-------------

A UVIS or VIMS index needs its supplement, which gives values that the observations
need, such as the window of a UVIS cube or the power state of each channel of a VIMS
cube:

- By default, the host reads the file beside the index whose name has
  ``_supplemental_index`` in place of ``_index``, in upper or lower case. That file must
  exist, and an index whose file name lacks ``_index`` raises
  :exc:`~oops.host.HostIndexError`.
- A path or URL reads that file instead, in any directory.
- None raises :exc:`~oops.host.HostIndexError`, unless ``row_dicts`` is given.

Each index row is merged with the supplement row for the same product, wherever that row
is in the supplement, because many supplements list the products in another order than
their index. A supplement row read ahead of its own index row is held until that row
comes, so the rows held grow with how far the two tables are out of step. The two
tables give the file differently, and the host compares the files without regard to
case, a leading slash, or the extension of the file name:

- A UVIS index gives the file in ``FILE_NAME``, such as
  ``/COUVIS_0010/DATA/D2005_001/EUV2005_001_00_35.LBL``, and its supplement in
  ``VOLUME_ID`` and ``FILE_SPECIFICATION_NAME``. No other column of the two rows is
  compared, because the two tables write several shared values in different forms.
- A VIMS index gives the cube in ``VOLUME_ID``, ``PATH_NAME``, and ``FILE_NAME``, such
  as ``COVIMS_0001``, ``/data/1999010T054026_1999010T060958``, and
  ``v1294638283_1.qub``, and its supplement gives the cube's label in ``VOLUME_ID`` and
  ``FILE_SPECIFICATION_NAME``. Every other column that both tables have must give the
  same value, two texts being the same when either one contains the other, in any case.

The host raises :exc:`~oops.host.HostIndexError`, with both tables in its message, when
the two do not list the same products, at the row where it finds the difference.

Other arguments
===============

``label``
    The index's PDS3 label, if it has already been parsed.

``row_dicts``
    The rows themselves, one dictionary per row, each already merged with its
    supplement row, as a list or any other iterable. The host then reads neither table,
    and ``supplement`` and ``label`` are ignored.

``filter``
    A dictionary of column names and the values to keep. A row is kept when each column
    equals its value, is one of a set of values, or falls in a range given as a tuple of
    two values, bounds included. The filter tests the merged row as the tables give it,
    before the host changes any value (see below), so a time is compared as the table
    writes it.

``pds3_options``
    Options for the PDS3 label parser. The index's label is parsed with all of them, and
    the supplement's label with the method alone. The tables' labels are parsed as they
    are written, with the strict method unless the options give another.

``select``, the options of the host, and the standard overrides
    The same as for ``from_file`` (see :doc:`user_guide_files`), applied to every row:
    ``fast_distortion`` and ``return_all_planets`` for ISS, and ``enclose`` for UVIS,
    which changes nothing, because a row gives one window.

Any other keyword raises Python's :exc:`TypeError` for an unexpected keyword argument,
so that a misspelled argument is not silently ignored.

What one row gives
==================

Each row gives observations like those of an astrometry read of the product, without
``data``, built from the row's values as the tables give them.

ISS
---

- The time, the camera, the field of view, the target, and the light source come from
  the row's columns as they come from a label (see :doc:`user_guide_geometry`). The
  exposure lasts ``EXPOSURE_DURATION``, and a row whose exposure is zero gives a
  Snapshot whose exposure is zero.
- The clock counts are those of the row, so those of an early cruise image are the ones
  that the table writes (see :doc:`user_guide_appendix_cruise`).

UVIS
----

The row gives one window, so it gives one observation. Its kind comes from
``DATA_OBJECT_TYPE``, ``QUBE``, ``TIME_SERIES``, or ``SPECTRUM``, and its other values
from these columns:

- the window and binning of a cube or a spectrum, from ``WINDOW_MINIMUM_LINE_NUMBER``,
  ``WINDOW_MAXIMUM_LINE_NUMBER``, ``LINE_BINNING_FACTOR``, ``MINIMUM_BAND_NUMBER``,
  ``MAXIMUM_BAND_NUMBER``, and ``BAND_BINNING_FACTOR``;
- the number of samples of a cube or a series, from ``LINE_SAMPLES``;
- the sampling interval of an HSP series, from ``INTEGRATION_DURATION`` in milliseconds,
  and of an HDAC series, from ``DWELL_TIME``, in integrations of 125 milliseconds.

A row does not give the number of lines of a cube. The host gives a cube whose window
bins to a single line one line, and any other cube 64 lines.

VIMS
----

The row gives the pair of a cube, with these values:

- The dimensions of the cube are the supplement's ``CORE_SAMPLES``, ``CORE_BANDS``, and
  ``CORE_LINES`` when it has them. Otherwise the samples and lines are the swath,
  ``SWATH_WIDTH`` by ``SWATH_LENGTH``, and the bands are 352, because a row does not
  give the band count. In the ``POINT`` mode, a row without these columns is taken to
  hold 1 sample and 64 lines, and in the ``OCCULTATION`` mode 64 samples and 64 lines,
  the size of nearly every such cube.
- The exposure of each channel is the supplement's ``IR_EXPOSURE_DURATION`` and
  ``VIS_EXPOSURE_DURATION`` when it has them, and otherwise the index's
  ``IR_EXPOSURE`` and ``VIS_EXPOSURE``. A channel whose exposure is zero or negative is
  off, because only the cube's label holds its real exposure.
- The power state and sampling mode of each channel come from ``IR_POWER_STATE_FLAG``,
  ``VIS_POWER_STATE_FLAG``, ``IR_SAMPLING_MODE_ID``, and ``VIS_SAMPLING_MODE_ID``.
- When the supplement gives a ``BACKPLANE_SCLK_START_COUNT`` that is not blank, the time
  of that clock count is the start of the cube in place of ``START_TIME`` (see
  :doc:`user_guide_appendix_vims_timing`).

Subfields
---------

The observations of a row have the subfields of an astrometry read (see
:doc:`user_guide_metadata`), except ``label_dict``, ``header_dict``, and the file
subfields:

``dict``
    The merged row exactly as the tables give it, null values included, with the
    ``_mask`` entry that the table reader gives beside each column, which is True where
    the value is a declared null or could not be read. There are two exceptions:

    - ``START_TIME`` and ``STOP_TIME`` are UTC text in the form of the labels' times,
      such as ``2004-02-06T02:07:06.418Z`` for ``2004-037T02:07:06.418``, unless the
      value is masked or is not a valid time. Every other time, such as the
      ``IMAGE_TIME`` of an ISS row, is as the table writes it.
    - The ISS tables write a clock count without its trailing zeros, such as
      ``1473199010.12``, where the label writes ``1473199010.120``. A clock count of an
      ISS row with fewer than three digits after the point is padded on the right with
      zeros, and one without a point is followed by ``.000``.

``filepath`` and ``basename``
    The row's ``VOLUME_ID`` and ``FILE_SPECIFICATION_NAME`` joined by a slash, as the
    tables give them, and the last part of that path. For ISS the path is that of the
    image file, such as ``COISS_2001/data/1454725799_1455008789/N1454725799_1.IMG``, and
    for UVIS and VIMS that of the label, such as
    ``COUVIS_0010/DATA/D2005_001/EUV2005_001_00_35.LBL``. The path is relative to the
    volumes directory of the archive; a caller that wants a file joins it with its own
    copy or URL of that directory. Reading an index opens no product file, so a row has
    no ``image_url``, ``image_abspath``, ``label_url``, or ``label_abspath``.

As for a file, a row whose pointing the C kernels do not hold still gives its
observations, and their frames raise the SPICE error when they are used, so one product
without pointing does not stop the rest of the index.

Reading an index through oops.Host
==================================

:meth:`oops.host.Host.from_index` recognizes the index of each instrument and passes it,
with every other argument, to the host's ``from_index``, which reads the index and its
supplement itself. The two calls give the same observations. The index is recognized
from its label or, when the label cannot tell, from its first row:

ISS
    A label whose path contains ``COISS``, in any case, or a first row whose
    ``INSTRUMENT_HOST_NAME`` begins with ``CASSINI`` and whose ``INSTRUMENT_NAME`` begins
    with ``IMAGING SCIENCE``.

UVIS
    A label whose path contains ``COUVIS``, in any case, or a first row whose
    ``DATA_SET_ID`` is that of a UVIS data set, such as ``CO-S-UVIS-2-CUBE-V1.2``.

VIMS
    A label whose ``INSTRUMENT_HOST_ID`` is ``CO`` and whose ``INSTRUMENT_ID`` is
    ``VIMS``, or a first row whose ``VOLUME_ID`` begins with ``COVIMS_``.
