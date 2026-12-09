=============================
Time, Pointing, and Targets
=============================

Time
====

ISS
---

``EXPOSURE_DURATION`` gives the exposure in milliseconds. When the shutter was enabled,
the exposure ends at ``IMAGE_TIME``, the close of the shutter, and starts
``EXPOSURE_DURATION`` earlier. When it was disabled, as ``SHUTTER_STATE_ID`` of
``DISABLED`` says, the exposure starts at ``START_TIME`` and lasts
``EXPOSURE_DURATION``. The Snapshot's default cadence covers exactly that interval, and
an exposure of zero gives a Snapshot whose exposure is zero.

UVIS
----

Every observation starts at ``START_TIME``. The samples of a cube follow one another,
each an integration that lasts ``INTEGRATION_DURATION`` seconds, and a spectrum is one
such integration. The samples of a series follow one another every
``SAMPLING_PARAMETER_INTERVAL`` milliseconds of its ``TIME_SERIES`` object. The host
uses ``STOP_TIME`` only to choose the kernels.

VIMS
----

A VIMS cube is built up pixel by pixel in the IR channel and line by line in the VIS
channel, so each pixel has a time of its own. The exposures and delays of the label
give the timing, starting at ``START_TIME``, or at the first time of the cube's time
backplanes when the cube has them and its array is read.
:doc:`user_guide_appendix_vims_timing` describes the timing in full.

Pointing
========

By default the pointing comes from the C kernels, through the SPICE frame of the
instrument, and the position of the spacecraft from its SPICE ephemerides.

The SPICE frame of each ISS camera, ``CASSINI_ISS_NAC`` or ``CASSINI_ISS_WAC``, has its
*x* axis to the left and its *y* axis up in the image, while OOPS expects them to the
right and down. The host therefore registers the SPICE frame as
``CASSINI_ISS_NAC_FLIPPED`` or ``CASSINI_ISS_WAC_FLIPPED`` and defines the camera frame,
under the SPICE name, from it, with its *x* and *y* axes reversed, a rotation of 180°
about the boresight. The
``spice_to_frame`` subfield holds that rotation.

A UVIS or VIMS observation uses the SPICE frame of its detector or channel as it is:
``CASSINI_UVIS_EUV``, ``CASSINI_UVIS_FUV``, ``CASSINI_UVIS_HSP``, ``CASSINI_UVIS_HDAC``,
``CASSINI_VIMS_V``, or ``CASSINI_VIMS_IR``. The IR channel of a VIMS cube uses the frame
of its solar port, ``CASSINI_VIMS_IR_SOL``, when ``TARGET_NAME`` is ``SUN`` or
``OBSERVATION_ID`` contains ``_SOL``. The ``spice_to_frame`` subfield of these
observations is the identity matrix, because their frame is the SPICE frame itself.

The hosts do not check that the C kernels hold the pointing of an observation. An
observation without pointing is still built, and its frame raises the SPICE error, such
as ``SPICE(NOFRAMECONNECT)``, when it is used.

A caller that has better pointing can pass it with the ``frame`` override, for example
as a :class:`~oops.frame.Cmatrix`, which is used as it is given. The host then loads no
C kernels for the observation.

Three subfields describe the pointing for a caller that works with the C kernels
directly: ``ck_object_id`` is -82000, the spacecraft whose attitude the C kernels give;
``ck_sclk_id`` is -82, the spacecraft clock of those kernels; and
``spice_frame_is_frozen`` is False, because every instrument frame turns with the
spacecraft and is never fixed to one attitude.

Targets and light sources
=========================

The target body comes from ``TARGET_NAME``. Each host replaces the names that are not
bodies that OOPS knows, and a few that the labels misspell, by fixed rules, and any
other name is the target as it is, whether or not SPICE knows it. ``NONE`` means that
no body was the target.

ISS
---

.. list-table::
   :header-rows: 1

   * - ``TARGET_NAME``
     - Target
   * - ``ERRIAPO``, ``K07S4``, ``S8_2004``, ``S14_2004``, ``S18_2004``, ``SKADI``,
       ``SUTTUNG``, ``THRYM``
     - ``ERRIAPUS``, ``AEGAEON``, ``FORNJOT``, ``HATI``, ``BESTLA``, ``SKATHI``,
       ``SUTTUNGR``, ``THRYMR``
   * - ``S12_2004``, ``S13_2004``
     - ``S/2004_S_12``, ``S/2004_S_13``
   * - ``DARK SKY``, ``SKY``, ``UNK``, or no name at all
     - ``NONE``
   * - ``FOMALHAUT``, ``SPICA``
     - ``NONE``, with the star as the light source

UVIS
----

.. list-table::
   :header-rows: 1

   * - ``TARGET_NAME``
     - Target
   * - ``AG``, ``ATLAS:``, ``DA``, ``ME``, ``PL``, ``PO``
     - ``AEGAEON``, ``ATLAS``, ``DAPHNIS``, ``METHONE``, ``PALLENE``, ``POLYDEUCES``
   * - ``CALIB``, ``IPH``, ``N/A``, ``SKY``, ``SOLAR WIND``, ``STAR``, ``UNK``
     - ``NONE``

VIMS
----

.. list-table::
   :header-rows: 1

   * - ``TARGET_NAME``
     - Target
   * - ``DARK SKY``, ``DUST``, ``OTHER``, ``SKY``, ``UNK``
     - ``NONE``
   * - ``FOMALHAUT``, ``SPICA``
     - ``NONE``, with the star as the light source

Rings
-----

An ISS image or a VIMS cube of the rings has the ring plane as its target. Such an
observation is known by its ``OBSERVATION_ID``, which has the form
``ISS_053RI_PHOTOMDRK002_PRIME``: when its second part ends in ``RI`` or in one of
``RA`` through ``RG``, the target is ``JUPITER_RING_PLANE`` for an observation before
noon TDB on 2002 December 31, and ``SATURN_RING_PLANE`` after it.

Stars
-----

The light source is the Sun, except in an observation of a star. Besides the
``TARGET_NAME`` of the stars above, the UVIS and VIMS hosts look for a star in
``OBSERVATION_ID``, in its third part, without its last three digits, such as
``ALPVIROCC`` in ``UVIS_034RI_ALPVIROCC001_PRIME``. They remove a leading ``UR`` and an
ending that gives the kind of observation, and look up the rest among the stars that
OOPS knows; if OOPS knows that star, it is the light source. The endings are ``OCC``,
``TI``, ``V1``, ``RDI``, ``TKA``, ``TKB``, and ``TKC`` for UVIS, and for VIMS ``CAL``,
``OCC``, ``OCCA``, ``OCCB``, and ``OCCAB``, one of which must be there. Some codes are
spelled differently from the star's name in OOPS, and the hosts replace them first:

.. list-table::
   :header-rows: 1

   * - Host
     - Code in ``OBSERVATION_ID``
     - Star
   * - UVIS
     - ``205839``, ``ALPCRUSA``, ``BETCENSA``, ``CWLEON``, ``SAKAPCEN``, ``SPICARAST``,
       ``ZETAORI``
     - ``b Cen`` (also named ``SAO 205839``), ``ALPCRU``, ``BETCEN``, ``CW Leo``,
       ``KAPCEN``, ``SPICA``, ``ZETORI``
   * - VIMS
     - ``ALCENA``, ``ALPBO``, ``CWSTAR``, ``GAMCRUETA``
     - ``alf01 Cen``, ``alf Boo``, ``CW Leo``, ``gam Cru``

For example, ``UVIS_034RI_URZETAORIOCC001_PRIME`` gives the code ``ZETAORI``, which
becomes ``ZETORI``, and the star ``zet Ori`` is the light source. The PDS3 labels of
UVIS products give ``OBSERVATION_ID`` as a number, such as 61942, which is not the name
of a star; the UVIS index gives it as text.

The ``target`` and ``lightsource`` overrides replace the target and the light source,
and the raw ``TARGET_NAME`` stays in ``dict`` and in the ``label_target`` subfield.

Planets and kernels
===================

An observation before noon TDB on 2002 December 31 is taken to be in the Jupiter system,
and any later one in the Saturn system. The ``spice_kernels`` subfield lists the basenames
of the furnished kernels of the spacecraft and the instrument that apply to the
observation, with those of that planet and its moons. When the ISS option
``return_all_planets`` is True, it lists those of the eight planets from Mercury to
Neptune in place of that planet. It lists no C kernel when a ``frame`` override gives
the pointing.
