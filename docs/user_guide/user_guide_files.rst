=====================
Reading an Image File
=====================

The ``from_file`` method of each host makes the OOPS observations of one product:

.. code-block:: python

   from host_cassini import CassiniISS, CassiniUVIS, CassiniVIMS

   snapshot = CassiniISS.from_file(
       'COISS_2001/data/1454725799_1455008789/N1454725799_1.IMG')
   obs = CassiniUVIS.from_file('COUVIS_0010/DATA/D2005_001/EUV2005_001_00_35.LBL')
   (vis, ir) = CassiniVIMS.from_file(
       'COVIMS_0010/data/2006002T160435_2006011T064942/v1514910706_1.qub')

:meth:`~host_cassini.oops.iss.CassiniISS.from_file` gives one
:class:`~oops.observation.Snapshot` for an ISS image.
:meth:`~host_cassini.oops.uvis.CassiniUVIS.from_file` gives one observation for a UVIS
product, or a tuple of them for a cube with several windows.
:meth:`~host_cassini.oops.vims.CassiniVIMS.from_file` gives the pair of observations of
a VIMS cube, VIS first and IR second.

What is read
============

What a host reads depends on the file it is given and on the ``astrometry`` option. An
astrometry read is for work that needs only the time and the geometry of the product,
so it leaves the data unread. Each host also accepts the parsed content of a file in
place of its path, and reads it as the file it came from.

ISS
---

A path that ends in ``.lbl``, in any case, is read as a PDS3 label, and any other file
as a VICAR file. The parsed content may be a :class:`~pdsparser.Pds3Label`, a
:class:`~vicar.VicarLabel`, or a :class:`~vicar.VicarImage`.

.. list-table::
   :header-rows: 1

   * - Input
     - Normal read
     - With ``astrometry=True``
   * - VICAR file
     - The VICAR file alone: its header and its array.
     - The VICAR file's header alone.
   * - PDS3 label
     - The label, and the VICAR file that its ``^IMAGE`` pointer gives, in the label's
       directory.
     - The label alone. The VICAR file need not exist.

The host always reads the array where the VICAR file's own header places it, and never
at the record that the label's ``^IMAGE`` pointer gives, because that record is one too
early in a calibrated label and in some raw labels. The
array must have the lines and samples that the label's ``IMAGE`` object gives.

UVIS
----

The host reads a UVIS product from its PDS3 label, given by its path or as a parsed
:class:`~pdsparser.Pds3Label`. A normal read reads the label and the data file that the
pointer of its ``QUBE``, ``TIME_SERIES``, or ``SPECTRUM`` object gives, in the label's
directory. An astrometry read reads the label alone, and the data file need not exist.
The data file must hold exactly the number of values that the label describes.

VIMS
----

A path that ends in ``.lbl``, in any case, is read as the detached PDS3 label of a cube,
and any other file as a cube, whose own label the host reads. The parsed content may be
a :class:`~pdsparser.Pds3Label` of either.

.. list-table::
   :header-rows: 1

   * - Input
     - Normal read
     - With ``astrometry=True``
   * - Cube
     - The cube: its label and its array.
     - The cube's label alone.
   * - PDS3 label
     - The detached label, and the cube that its ``^QUBE`` pointer gives, in the label's
       directory.
     - The detached label alone. The cube need not exist.

The metadata come from whichever label was read, as :doc:`user_guide_metadata`
describes. A normal read also reads the time backplanes of a cube that has them (see
:doc:`user_guide_appendix_vims_timing`).

The PDS3 labels
===============

Each host parses a product label with the strict method of the PDS3 label parser, after
correcting the defects of the archive's labels that this method refuses
(see :doc:`user_guide_appendix_labels`). With these corrections, every current label of
the three instruments parses. The ``pds3_options`` argument passes options to the parser
and can choose another method.

Each time is given as the text that the label writes. Two cases are not supported. A
set or sequence of times written with spaces instead of commas, which only the loose
method accepts, makes the read fail. And a :class:`~pdsparser.Pds3Label` given without its
source text has its text corrected as the host corrects a label that it reads, and is
parsed again with ``pds3_options``, so one parsed with other options, such as
``first_suffix=False`` for a label that repeats a time keyword, can fail too.

File subfields
==============

The file subfields name the data file, the image file of ISS, the data file of UVIS, or
the cube of VIMS, also when the input is the label:

``filepath`` and ``basename``
    The path of the data file and its name.

``image_url``
    The absolute path or URL of the data file.

``image_abspath``
    The path of the data file on the local disk: the file itself if it is local, or the
    copy that the read downloaded into the local cache if it is remote. It is present
    whenever the read opened the data file, reading a header or a cube's label alone
    included, which an astrometry read of a detached label does not.

``label_url`` and ``label_abspath``
    The absolute path or URL of the detached PDS3 label and its path on the local disk,
    present only when the detached label was read.

Options
=======

The ``astrometry`` and ``pds3_options`` arguments, described above, belong to every
host. These options are particular to one host:

``fast_distortion`` (ISS)
    ``True``, ``False``, or ``None``, as :doc:`user_guide_products` describes.

``return_all_planets`` (ISS)
    True lists in the ``spice_kernels`` subfield the kernels of the eight planets from
    Mercury to Neptune, and not only those of Jupiter or Saturn, whichever the spacecraft
    was near.

``enclose`` (UVIS)
    True to give one observation for a cube with several windows, as
    :doc:`user_guide_products` describes.

The ``select`` option chooses among the observations of the product:

ISS
    An image gives one Snapshot, which the default, None, returns. Any other value is
    applied to a tuple holding that Snapshot: 0 or -1 returns the Snapshot, a slice
    returns a tuple, any other index raises :exc:`~oops.OopsIndexError`, and a name
    raises :exc:`~oops.OopsValueError`.

UVIS
    None returns the observation, or the tuple of a cube with several windows. Any other
    value is applied to the observations as a tuple, a single one as a tuple of one: an
    index returns one observation, such as ``select=1`` for the second window, and a
    slice or a tuple of indices returns a tuple. A name raises
    :exc:`~oops.OopsValueError`.

VIMS
    None returns the pair. An index or the name of a channel, ``'VIS'`` or ``'IR'`` in
    any case, returns that channel's observation, which is None if the channel is off.
    A slice or a tuple returns a tuple.

The standard OOPS overrides, ``target``, ``lightsource``, ``path``, ``frame``,
``cadence``, ``fov``, ``calibrations``, ``timeshift``, ``navigation``, ``tracker``, and
``parallel``, replace what the host would otherwise build, in every observation that the
call gives. They are listed with each ``from_file`` method.

- A ``frame`` override, such as a :class:`~oops.frame.Cmatrix`, is used as it is given.
  The host then loads no C kernels for the product, and the ``spice_kernels`` subfield
  lists none.
- A ``fov`` override is used as it is given: for UVIS it replaces the field of view
  after windowing and binning, and for VIMS it replaces the field of view of both
  channels, so it is best given with a ``select`` that chooses one.
- ``tracker`` and ``parallel`` cannot both be given.

To start from a pointing offset in pixels, *(du, dv)*, convert it to angles with the
field of view and pass it as ``navigation``:

.. code-block:: python

   from host_cassini import CassiniISS

   path = 'COISS_2001/data/1454725799_1455008789/N1454725799_1.LBL'
   (du, dv) = (3.5, -2.0)      # the offset in pixels

   obs = CassiniISS.from_file(path, astrometry=True)
   obs = CassiniISS.from_file(path, navigation=obs.fov.offset_angles_from_duv((du, dv)))

Any other keyword raises Python's :exc:`TypeError` for an unexpected keyword argument,
so that a misspelled argument is not silently ignored.

Reading a file through oops.Host
================================

:meth:`oops.host.Host.from_file` recognizes the PDS3 label or the VICAR header of an ISS
image, the PDS3 label of a UVIS product, and the label of a VIMS cube or its detached
label, and passes the file, with every other argument, to the host's ``from_file``. A
label or a cube is passed as its path, and the host reads it itself, with its own
corrections. A VICAR file is passed as the VICAR content that OOPS read to recognize
it, so the host does not read it twice. A UVIS data file is not recognized; open the
product from its label.
