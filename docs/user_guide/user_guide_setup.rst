=====
Setup
=====

Installation
============

The package needs Python 3.11 or later and installs from PyPI:

.. code-block:: sh

   pip install rms-host-cassini

It brings in OOPS (``rms-oops``) and the readers that the hosts use for PDS3 labels,
VICAR files, and PDS3 index tables.

SPICE kernels
=============

The geometry of every observation comes from the Cassini SPICE kernels. The hosts read
them through ``spicedb``, which is distributed with OOPS and finds them with two
environment variables:

``SPICE_PATH``
    The directory that holds the kernels, as a local path or a URL. If it is not set,
    ``$OOPS_RESOURCES/SPICE`` is used.

``SPICE_SQLITE_DB_NAME``
    The SQLite database that lists the kernels. If it is not set, ``SPICE.db`` in the
    ``SPICE_PATH`` directory is used.

The kernels and the database are the ones that OOPS itself uses. The
`rms-oops README <https://github.com/SETI/rms-oops#environment-variables>`_ describes
these variables and the ``SPICE`` directory of ``$OOPS_RESOURCES`` that holds them.
The Ring-Moon Systems Node publishes these resources, the kernels and ``SPICE.db``
included, at ``https://storage.googleapis.com/rms-node-oops-resources``, a URL that
``OOPS_RESOURCES`` can name directly.

The three hosts share one set of kernels, which they select from the database once, for
the mission from 1997 October 1 through 2017 October 1:

- the leap-second kernel;
- the ephemerides and the planetary constants of the planets and their moons, the
  irregular moons included, and the Saturn system's rotation models of the small moons;
- the spacecraft clock kernel, and the frame and instrument kernels of ISS, UVIS, VIMS,
  and CIRS;
- the reconstructed ephemerides of the spacecraft, from the kernel set
  ``CAS-SPK-RECONSTRUCTED``;
- the C kernels, which give the pointing of the spacecraft: the reconstructed kernels of
  ``CAS-CK-RECONSTRUCTED``, the reconstructed kernels of the Jupiter flyby, from
  ``CAS-CK-JUP``, the gapfill kernels of ``CAS-CK-GAPFILL``, and the C kernels of the
  cruise.

The database does not list the cruise C kernels, which cover 1997 October 15 through
2004 January 1, so the hosts read them from fixed names in the ``Cassini/CK-cruise``
directory of ``SPICE_PATH``, from ``97288_98002rc.bc`` through ``03363_04002ra.bc``.
Where two C kernels cover the same time, the reconstructed kernels of the Jupiter flyby
take precedence over the other reconstructed kernels, these take precedence over the
cruise kernels, and every one of them takes precedence over the gapfill kernels.

The hosts load the ephemerides of the spacecraft and the C kernels only as an
observation needs them. They divide the mission into 240 equal parts of about a month,
and the first observation that falls in a part loads every kernel that covers that part,
with 12 hours to spare at either end. The gapfill kernels are loaded all at once, when
the hosts are initialized. Importing the package loads no kernels.

Registering the hosts
=====================

The host classes import lazily. ``import host_cassini`` gives access to
:class:`~host_cassini.oops.iss.CassiniISS`, :class:`~host_cassini.oops.uvis.CassiniUVIS`,
and :class:`~host_cassini.oops.vims.CassiniVIMS` without importing OOPS until a class is
first used. Importing ``host_cassini.oops`` registers all three hosts with
:class:`~oops.host.Host`, so that :meth:`oops.host.Host.from_file` recognizes an ISS
image, a UVIS product, or a VIMS cube:

.. code-block:: python

   import oops
   import host_cassini.oops

   obs = oops.Host.from_file('COISS_2001/data/1454725799_1455008789/N1454725799_1.IMG')

Initialization
==============

The first call to the ``from_file`` or ``from_index`` method of any of the three hosts
loads the leap-second kernel, defines the planets, their moons, and the path of the
spacecraft, and selects the kernels described above. The first call to each host also
reads the instrument kernel of its instrument and, for ISS and UVIS, defines the fields
of view. To select other kernels, call the ``initialize`` method of a host before
opening the first product:

.. code-block:: python

   from host_cassini import CassiniISS

   CassiniISS.initialize(ck='predicted', asof='2010-01-01')

:meth:`~host_cassini.oops.iss.CassiniISS.initialize`,
:meth:`~host_cassini.oops.uvis.CassiniUVIS.initialize`, and
:meth:`~host_cassini.oops.vims.CassiniVIMS.initialize` take the same keyword arguments:

``ck``
    The C kernels to load, ``'reconstructed'`` (the default), ``'predicted'``, or
    ``'none'``, in any case. ``'reconstructed'`` loads the kernel sets described above.
    ``'predicted'`` loads the kernel set ``CAS-CK-PREDICTED`` alone. ``'none'`` loads no
    C kernels, and the caller furnishes them.

``spk``
    The ephemerides of the spacecraft to load, ``'reconstructed'`` (the default),
    ``'predicted'``, or ``'none'``, in any case. The first two load the kernel set
    ``CAS-SPK-RECONSTRUCTED`` or ``CAS-SPK-PREDICTED``. ``'none'`` loads none, and the
    caller furnishes them.

``gapfill``
    True, the default, to load the gapfill C kernels. They are never loaded when ``ck``
    is ``'predicted'`` or ``'none'``.

``planets``
    The planets whose bodies OOPS defines, by number from 1 for Mercury to 9 for Pluto,
    as one number or a tuple of them. None, the default, or 0 defines all nine. Saturn,
    planet 6, is always defined, because the spacecraft's path is defined from it. A
    number or a tuple without Saturn, an empty tuple included, gets it added; the
    tuple you give is not changed.

``irregulars``
    True, the default, to define the irregular moons.

``mst_pck``
    True, the default, to load the Saturn system's rotation models of the small moons.

``asof``
    A date, such as ``'2010-01-01'``, to use only the kernels that existed before it;
    None, the default, uses the latest kernels. It applies to the planetary kernels, the
    ephemerides of the spacecraft, the C kernels, the clock, frame, and instrument
    kernels, and the instrument kernel that each host reads in its first call. The
    cruise C kernels are the exception: they have no release date, so they are loaded
    whatever the date. The gapfill C kernels have no release date in the kernel
    database either, so when none of them was released by the date, every one of them
    is loaded, as without a date. With the database as it is, that is always the case.

The three hosts share these kernels, so the arguments of the first call to initialize
any host decide them. A later call to ``initialize``, of the same host or of another,
leaves the kernels as they are, and a host initialized later uses the kernels already
selected.

Image files and indexes
=======================

The archive itself is found without an environment variable. Each data file, PDS3
label, or index is passed by its path or URL, and a remote file is retrieved and cached
when it is read.
