======
Errors
======

The hosts report each kind of failure with one exception class. The classes come from
OOPS, so code that reads products from several instruments or missions can catch them
the same way.

Reading an image file
=====================

The ``from_file`` method of every host raises:

:exc:`~oops.host.HostFormatError`
    The label or the data file exists but cannot be interpreted: it lacks an item that
    the observation needs, such as the exposure duration or the start time, or gives a
    value that the host cannot use. The message gives the file that was passed and the
    failure. The cases particular to each host are listed below.

:exc:`~oops.host.PdsHostError`
    The PDS3 label cannot be parsed, even after the corrections of its text. The message
    gives the label.

:exc:`~oops.host.WrongHostError`
    The file is not a product of the host's instrument: the label or VICAR header of
    another instrument; for ISS, a file whose name does not end in ``.lbl`` and that is
    not a VICAR file; or, for UVIS and VIMS, a file that holds no PDS3 label. The message
    gives the file.

:exc:`FileNotFoundError`
    The file does not exist, or the data file that a PDS3 label points to does not
    exist, in a read that needs it.

:exc:`~oops.OopsIndexError`
    ``select`` is an index out of range.

:exc:`~oops.OopsValueError`
    ``select`` is a name that the host does not give its observations; the
    ``timeshift``, ``tracker``, or ``parallel`` override is invalid, as when ``tracker``
    and ``parallel`` are both given; or ``pds3_options`` gives an option that the parser
    does not accept, or a parsing method other than ``strict``, ``loose``,
    ``compound``, and ``fast``. The options are checked before any file is read. A PDS3
    label also raises this error if it holds a value that the parser cannot convert, such
    as the date 2005-02-30.

:exc:`~oops.OopsTypeError`
    ``select``, or an item of a tuple, is not an int, slice, or string.

:exc:`KeyError`
    No spacecraft clock kernel is furnished, so that the clock readings of the
    observation cannot be found (see :doc:`user_guide_metadata`). Under cspyce's
    ``RUNTIME`` error action this error is a :exc:`RuntimeError` instead.

:exc:`TypeError`
    A keyword argument is not one that the method accepts. This is Python's own error
    for an unexpected keyword argument.

The error of the SPICE toolkit
    The clock kernel cannot convert a clock count that the host converts, as for the
    clock counts of an early cruise ISS image or the time backplanes of a VIMS cube. Its
    message begins with the SPICE error code.

The first call to a host also initializes it (see :doc:`user_guide_setup`), and raises
:exc:`~oops.host.HostError` if the instrument kernel gives the field of view of an ISS
camera in units other than degrees, or :exc:`~oops.OopsValueError` if it gives a UVIS
field of view of a shape other than a rectangle or a circle.

Missing pointing raises no error here: the observation's frame raises the SPICE error
when it is used (see :doc:`user_guide_geometry`).

ISS
---

:exc:`~oops.host.HostFormatError` is also raised when the image file ends before its
array; when the array does not have the lines and samples that the label's ``IMAGE``
object gives; and when ``INSTRUMENT_MODE_ID`` is not ``FULL``, ``SUM2``, or ``SUM4``.

:exc:`~oops.host.VicarHostError` is raised when the VICAR content of a VICAR file cannot
be read: its header cannot be parsed, or its image has more than one band. The message
gives the file.

:exc:`~oops.OopsValueError` is also raised, before any file is read, when
``fast_distortion`` is not True, False, or None.

UVIS
----

:exc:`~oops.host.HostFormatError` is also raised when:

- the data file does not hold the number of values that the label describes;
- the data are not 2-byte unsigned integers with the most significant byte first, or a
  cube has suffix items;
- a cube has a number of lines other than 1 or 64;
- a cube or a spectrum is not of EUV or FUV, or a series not of HSP or HDAC, as the
  first letters of ``PRODUCT_ID`` give them;
- the line window of a cube is not a whole number of its line binning;
- a series or a spectrum has more than one column, or the sampling interval of a series
  is not in milliseconds.

VIMS
----

:exc:`~oops.host.HostFormatError` is also raised when:

- the cube ends before the array that its label describes;
- the cube has a number of bands other than 352, 256, or 96;
- the samples and lines of the cube do not make a whole number of frames of the swath,
  or several frames have a swath more than one line long;
- the swath and the cube make none of the kinds of observation that
  :doc:`user_guide_products` lists;
- the type of the core or of the suffix items is not recognized, or a line of the core
  does not fill a whole number of suffix items;
- the time backplanes do not give valid times, or they give the time of each pixel of an
  occultation cube whose VIS channel is on (see
  :doc:`user_guide_appendix_vims_timing`).

Reading a PDS3 index
====================

The ``from_index`` method of every host raises these when it is called:

:exc:`~oops.host.HostIndexError`
    For UVIS and VIMS, ``supplement`` is None and ``row_dicts`` is not given, or the
    index's file name holds no ``_index`` from which to find the supplement. For every
    host, a label does not describe a table. For ISS and VIMS, the index and its
    supplement have no column in common.

:exc:`~oops.host.PdsHostError`
    The PDS3 label of the index or of the supplement cannot be parsed.

:exc:`FileNotFoundError`
    The PDS3 label of the index or of a supplement that must be read does not exist.

:exc:`~oops.host.WrongHostError`
    The file is not an index of the host's instrument.

:exc:`~oops.OopsValueError`
    ``pds3_options`` gives an option that the parser does not accept or an invalid
    parsing method, as for ``from_file``; for ISS, ``fast_distortion`` is not True,
    False, or None; or the parser cannot convert a value in the label of the index or
    of the supplement.

:exc:`TypeError`
    A keyword argument is not one that the method accepts.

The iteration raises these when it reaches the row concerned, after the observations of
the rows before it, and ends there:

:exc:`~oops.host.HostIndexError`
    The two tables do not list the same products, a supplement read by product lists a
    product twice, two paired rows disagree in a column that they must share, or a table
    file holds a different number of rows than its label says.

:exc:`FileNotFoundError`
    A table file does not exist, which the iteration finds when it starts.

:exc:`KeyError`
    A row lacks a column that the observation needs, or a column that ``filter`` lists, or
    no spacecraft clock kernel is furnished. Under cspyce's ``RUNTIME`` error action the
    missing clock kernel is a :exc:`RuntimeError` instead.

:exc:`~oops.host.HostFormatError`
    The values of a UVIS or VIMS row cannot be used, for one of the reasons listed above
    for a label, such as a line window that is not a whole number of its line binning.

:exc:`~oops.OopsIndexError`, :exc:`~oops.OopsValueError`, and :exc:`~oops.OopsTypeError`
    ``select`` is not valid, as for ``from_file``, when the iteration reaches the first
    row that is given.

The rows are given as the tables give them, so a value that the observation cannot use
raises the error of the code that reads it. Missing pointing never stops the iteration:
the observation of a row without pointing raises the SPICE error only when its frame is
used.
