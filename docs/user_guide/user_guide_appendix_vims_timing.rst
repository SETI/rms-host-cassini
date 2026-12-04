===============================
Appendix: Timing of VIMS Cubes
===============================

A VIMS cube is not taken all at once. The IR channel takes its pixels one after another
along each line, and the VIS channel takes a whole line at a time, so each pixel of a
cube has a time of its own. This appendix describes how the host times each pixel, and
how a caller can find the time of any point of the field of view.

Terms
=====

Swath
    The pixels of one frame, ``SWATH_WIDTH`` samples by ``SWATH_LENGTH`` lines.

Exposure
    ``EXPOSURE_DURATION`` gives the exposure of each channel, IR first and VIS second,
    in milliseconds. In the IR channel it is the exposure of one pixel, and in the VIS
    channel the exposure of one line.

Delays
    ``INTERLINE_DELAY_DURATION`` is the pause between two lines, and
    ``INTERFRAME_DELAY_DURATION`` the pause between two frames, in milliseconds.

The host multiplies each exposure and each delay by 1.01725 before it uses it. The
timing starts at ``START_TIME``, or at the first time of the time backplanes, described
below. An exposure of the VIS channel is at least 10\ :sup:`-8` s.

The cadence of each kind of cube
================================

Each line of a cube takes a fixed time, the *line stride*: the longer of the IR
exposure times the swath width and the VIS exposure, plus the interline delay.

An image
    Line *k* starts *k* line strides after the start. In the VIS channel the whole line
    is exposed at once, for the VIS exposure. In the IR channel the pixels of the line
    follow one another from the start of the line, each exposed for the IR exposure.

A single line
    The VIS channel exposes the line once, for the VIS exposure. The IR channel takes
    its pixels one after another, each exposed for the IR exposure.

A swath of one pixel
    The IR channel takes the samples of each line one after another, each exposed for
    the IR exposure. Each line starts the IR exposure times the number of samples, plus
    the interline delay, after the one before. The VIS channel takes its pixels at the
    same times, each exposed for the VIS exposure. The observation gives the pixels in
    this order, one time step each.

A cube that holds several frames of one line each is timed as an image whose lines are
those frames, with the interframe delay in place of the interline delay.

The time backplanes
===================

Some cubes record the time of each pixel in two backplanes of their band suffix,
``SLICE_TIME_SECONDS`` and ``SLICE_TIME_TICKS``, which together give a reading of the
spacecraft clock: the seconds, plus the ticks in units of 1/15959 s. The host converts
the earliest and the latest readings to times with the Cassini spacecraft clock kernel,
converting the whole seconds as a count of the clock and adding the fraction in
seconds, and places the time of every other reading in proportion between those two.
When every reading after the first gives -8192 seconds, every pixel has the time of the
first.

For a cube whose ``OVERWRITTEN_CHANNEL_FLAG`` is ``ON``, as in an occultation, each IR
pixel starts at the time that the backplanes give it and lasts the IR exposure. Such a
cube must have its VIS channel off. For any other cube, the first time of the
backplanes replaces ``START_TIME`` as the start of the cadence above.

The host reads the backplanes only in a normal read of the cube, when it reads the
array; an astrometry read starts the timing at ``START_TIME``. A row of an index gives
no backplanes, but when its supplement gives a ``BACKPLANE_SCLK_START_COUNT`` that is not
blank, the time of that clock count replaces ``START_TIME`` as the start.

The time of a point in the field of view
========================================

:meth:`~host_cassini.oops.vims.CassiniVIMS.meshgrid_and_times` gives a
:class:`~oops.Meshgrid` that samples the field of view of a VIMS observation more finely
than its pixels, and the time at each point of the meshgrid, which is the time of the
pixel nearest that point:

.. code-block:: python

   from host_cassini import CassiniVIMS

   ir = CassiniVIMS.from_file(
       'COVIMS_0010/data/2006002T160435_2006011T064942/v1514910706_1.qub', select='IR')
   (meshgrid, times) = CassiniVIMS.meshgrid_and_times(ir, oversample=6, extend=1.5)

The step between two points of the meshgrid, in pixels of the field of view, is a factor
of the sampling mode divided by ``oversample``, which is 6 by default. The factor is 2
along the samples for the IR channel in the ``HI-RES`` and ``UNDER`` modes, 3 along each
axis for the VIS channel in the ``HI-RES`` mode, and 1 otherwise. ``extend``, 1.5 by
default, extends the meshgrid beyond each edge of the field of view by that many steps.
The method raises :exc:`~oops.host.WrongHostError` for an observation that is not of
VIMS, and :exc:`~oops.OopsValueError` for a VIS observation in the ``UNDER`` mode, or
any other channel and mode not listed here, whose pixel size it does not know.
