<!-- pyml disable MD025 -->
# rms-host-cassini

[![GitHub release; latest by date](https://img.shields.io/github/v/release/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/releases)
[![GitHub Release Date](https://img.shields.io/github/release-date/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/releases)
[![Test Status](https://img.shields.io/github/actions/workflow/status/SETI/rms-host-cassini/run-tests.yml?branch=main)](https://github.com/SETI/rms-host-cassini/actions)
[![Documentation Status](https://readthedocs.org/projects/rms-host-cassini/badge/?version=latest)](https://rms-host-cassini.readthedocs.io/en/latest/?badge=latest)
[![Code coverage](https://img.shields.io/codecov/c/github/SETI/rms-host-cassini/main?logo=codecov)](https://codecov.io/gh/SETI/rms-host-cassini)
<br />
[![PyPI - Version](https://img.shields.io/pypi/v/rms-host-cassini)](https://pypi.org/project/rms-host-cassini)
[![PyPI - Format](https://img.shields.io/pypi/format/rms-host-cassini)](https://pypi.org/project/rms-host-cassini)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/rms-host-cassini)](https://pypi.org/project/rms-host-cassini)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/rms-host-cassini)](https://pypi.org/project/rms-host-cassini)
<br />
[![GitHub commits since latest release](https://img.shields.io/github/commits-since/SETI/rms-host-cassini/latest)](https://github.com/SETI/rms-host-cassini/commits/main/)
[![GitHub commit activity](https://img.shields.io/github/commit-activity/m/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/commits/main/)
[![GitHub last commit](https://img.shields.io/github/last-commit/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/commits/main/)
<br />
[![Number of GitHub open issues](https://img.shields.io/github/issues-raw/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/issues)
[![Number of GitHub closed issues](https://img.shields.io/github/issues-closed-raw/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/issues)
[![Number of GitHub open pull requests](https://img.shields.io/github/issues-pr-raw/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/pulls)
[![Number of GitHub closed pull requests](https://img.shields.io/github/issues-pr-closed-raw/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/pulls)
<br />
![GitHub License](https://img.shields.io/github/license/SETI/rms-host-cassini)
[![Number of GitHub stars](https://img.shields.io/github/stars/SETI/rms-host-cassini)](https://github.com/SETI/rms-host-cassini/stargazers)
![GitHub forks](https://img.shields.io/github/forks/SETI/rms-host-cassini)
<!-- start-after-point -->

# Introduction

`rms-host-cassini` is the Cassini mission host for
[OOPS](https://github.com/SETI/rms-oops), the Object-Oriented Python SPICE toolkit for
observation geometry. It reads the data products of three instruments of the Cassini
orbiter, as the Planetary Data System (PDS) archives them: the images of the Imaging
Science Subsystem (ISS), the products of the Ultraviolet Imaging Spectrograph (UVIS),
and the cubes of the Visual and Infrared Mapping Spectrometer (VIMS). It turns each one
into OOPS observations: the data, together with the time, field of view, pointing,
target, and light source that OOPS needs to compute the geometry. It is a product of the
[PDS Ring-Moon Systems Node](https://pds-rings.seti.org).

# Features

- **One host per instrument**: `CassiniISS` makes a `Snapshot` of an ISS image,
  `CassiniUVIS` makes an observation of a UVIS product, or one for each window of a cube
  with several windows, and `CassiniVIMS` makes a pair of observations of a VIMS cube,
  one for each channel, VIS and IR, with None in place of a channel that is off.
- **Either file of a product**: an ISS image can be opened from its VICAR file or from
  its PDS3 label, and a VIMS cube from the cube file or from its PDS3 label.
- **Metadata from both labels**: when an ISS label is read together with its image file,
  the values in the label and in the VICAR header are merged under the PDS3 names, with
  one fixed choice for each value on which they disagree. Every time is the text that
  the label, the header, or the index table writes, such as `2005-016T13:01:59.864`.
- **Every current label**: the known defects of the archive's labels are corrected
  before the labels are parsed.
- **Whole volumes at once**: a metadata index, with its supplemental index for UVIS and
  VIMS, gives the observations of every product, without opening the products.
- **Kernels as they are needed**: the spacecraft ephemerides and C kernels are loaded a
  month of the mission at a time, the C kernels of the cruise included.
- **Targets and light sources**: target names that SPICE does not know are repaired, ISS
  and VIMS observations of the rings target the ring plane, and an observation of a
  star has that star as its light source.

# Installation

`rms-host-cassini` needs Python 3.11 or later. Install it from PyPI with:

```sh
pip install rms-host-cassini
```

The hosts also need the Cassini SPICE kernels. The
[setup chapter](https://rms-host-cassini.readthedocs.io/en/latest/user_guide/user_guide_setup.html)
of the user guide describes the kernels and the environment variables that locate them.

# Quick Start

Importing `host_cassini.oops` registers the hosts with `oops.Host`, which can then open
any supported Cassini file:

```python
import oops
import host_cassini.oops

obs = oops.Host.from_file('COISS_2001/data/1454725799_1455008789/N1454725799_1.IMG')
```

Each host class can also be used directly, for one product or for every product in a
volume:

```python
from host_cassini import CassiniISS, CassiniUVIS, CassiniVIMS

snapshot = CassiniISS.from_file('COISS_2001/data/1454725799_1455008789/N1454725799_1.LBL')
obs = CassiniUVIS.from_file('COUVIS_0010/DATA/D2005_001/EUV2005_001_00_35.LBL')
(vis, ir) = CassiniVIMS.from_file(
    'COVIMS_0010/data/2006002T160435_2006011T064942/v1514910706_1.qub')
ir = CassiniVIMS.from_file(
    'COVIMS_0010/data/2006002T160435_2006011T064942/v1514910706_1.qub', select='IR')
snapshots = list(CassiniISS.from_index(
    'metadata/COISS_2xxx/COISS_2001/COISS_2001_index.lbl'))
```

Replace each path with the location of the file in your copy of the archive, or with
its URL. `from_index` returns an iterator, which builds each row's observations when the
loop reaches it; `list()` builds them all at once. A UVIS or VIMS index also needs the
supplemental index beside it.

# Documentation

The [documentation](https://rms-host-cassini.readthedocs.io) holds the user guide and
the API reference. To build it locally, run `make html` in the `docs` directory after
installing the package with its `docs` extra.

# Contributing

Information on contributing to this package can be found in the
[Contributing Guide](https://github.com/SETI/rms-host-cassini/blob/main/CONTRIBUTING.md).

# Links

- [Documentation](https://rms-host-cassini.readthedocs.io)
- [Repository](https://github.com/SETI/rms-host-cassini)
- [Issue tracker](https://github.com/SETI/rms-host-cassini/issues)
- [PyPi](https://pypi.org/project/rms-host-cassini)

# Licensing

This code is licensed under the [Apache License v2.0](https://github.com/SETI/rms-host-cassini/blob/main/LICENSE).
