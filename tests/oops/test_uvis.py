##########################################################################################
# tests/oops/test_uvis.py
##########################################################################################
"""Tests for the Cassini UVIS host, host_cassini.oops.uvis."""

import pathlib
import re
from collections.abc import Callable
from typing import Any

import julian
import numpy as np
import oops
import pytest
from conftest import (approx_time, TEST_FILES, FakeSpice, FakeSpiceDB, exposure_sclk,
                      pds3_lines, refuse_sclk, write_table)
from filecache import FCPath
from pdsparser import Pds3Label

import host_cassini.oops.uvis as uvis
from host_cassini.oops._cassini import _Cassini
from host_cassini.oops.uvis     import CassiniUVIS

START_TIME = '2005-01-01T00:00:00.000'
STOP_TIME = '2005-01-01T00:01:00.000'

# Slit half-widths in degrees, as in the UVIS instrument kernel
SLIT_REF_DEG = 0.75
SLIT_CROSS_DEG = 0.05
CIRCLE_REF_DEG = 0.1

SPECTRAL_IDS = range(-82845, -82839)    # FUV and EUV at each slit state
CIRCULAR_IDS = range(-82848, -82845)    # HSP, HDAC and SOLAR


def uvis_ik_dict(*, shape: str = 'RECTANGLE') -> dict[str, Any]:
    """The parts of the UVIS instrument kernel that the host reads, keyed by NAIF ID."""

    slit = {'FOV_SHAPE': shape, 'FOV_REF_ANGLE': SLIT_REF_DEG,
            'FOV_CROSS_ANGLE': SLIT_CROSS_DEG}
    circle = {'FOV_SHAPE': 'CIRCLE', 'FOV_REF_ANGLE': CIRCLE_REF_DEG}
    ins: dict[int, dict[str, Any]] = dict.fromkeys(SPECTRAL_IDS, slit)
    ins.update(dict.fromkeys(CIRCULAR_IDS, circle))
    return {'INS': ins}


@pytest.fixture(autouse=True)
def uvis_kernel(fake_spicedb: FakeSpiceDB) -> FakeSpiceDB:
    """The fake spicedb, returning the UVIS instrument kernel."""

    fake_spicedb.kernel_dict = uvis_ik_dict()
    return fake_spicedb


def label_keywords(product_id: str, **changes: Any) -> dict[str, Any]:
    """The top-level label keywords that the UVIS host reads."""

    keywords = {
        'PRODUCT_ID'          : product_id,
        'START_TIME'          : START_TIME,
        'STOP_TIME'           : STOP_TIME,
        'INSTRUMENT_HOST_NAME': 'CASSINI_ORBITER',
        'INSTRUMENT_ID'       : 'UVIS',
        'TARGET_NAME'         : 'SATURN',
        'OBSERVATION_ID'      : 'UVIS_000SA_TEST001_PRIME',
        'INTEGRATION_DURATION': 2.,
        'SLIT_STATE'          : 'HIGH_RESOLUTION',
    }
    keywords.update(changes)
    return keywords


def write_label(directory: pathlib.Path, name: str, keywords: dict[str, Any],
                obj: list[str]) -> pathlib.Path:
    """Write a detached PDS3 label from its keywords and object lines; return its path."""

    text = ['PDS_VERSION_ID = PDS3', 'RECORD_TYPE = FIXED_LENGTH', 'RECORD_BYTES = 2',
            'FILE_RECORDS = 1']
    text += pds3_lines(keywords) + obj + ['END', '']
    path = directory / (name + '.LBL')
    path.write_text('\r\n'.join(text))
    return path


def qube_values(bands: int, lines: int, samples: int) -> np.ndarray:
    """Distinct qube values in (sample, line, band) order, band fastest as in the file."""

    return np.arange(samples * lines * bands, dtype='>u2').reshape(samples, lines, bands)


def write_qube(directory: pathlib.Path, *, bands: int = 8, lines: int = 1,
               samples: int = 3, window: dict[str, Any] | None = None,
               data_name: str = 'FUV2005_001_00_00.DAT', **changes: Any) -> pathlib.Path:
    """Write a FUV QUBE and its label; return the label's path.

    The default window covers all 64 lines and every band, unbinned in band.
    """

    qube_values(bands, lines, samples).tofile(directory / data_name)
    window = window or {'UL_CORNER_LINE': 0, 'LR_CORNER_LINE': 63, 'LINE_BIN': 64,
                        'UL_CORNER_BAND': 0, 'LR_CORNER_BAND': bands - 1,
                        'BAND_BIN': 1}
    keywords = label_keywords('FUV2005_001_00_00', **changes)
    keywords['^QUBE'] = 'FUV2005_001_00_00.DAT'
    obj = ['OBJECT = QUBE', '  AXES = 3', '  AXIS_NAME = (BAND, LINE, SAMPLE)',
           f'  CORE_ITEMS = ({bands}, {lines}, {samples})', '  CORE_ITEM_BYTES = 2',
           '  CORE_ITEM_TYPE = MSB_UNSIGNED_INTEGER', '  SUFFIX_ITEMS = (0, 0, 0)']
    obj += pds3_lines(window, indent='  ') + ['END_OBJECT = QUBE']
    return write_label(directory, 'FUV2005_001_00_00', keywords, obj)


def write_time_series(directory: pathlib.Path, product_id: str = 'HSP2005_001_00_00',
                      *, rows: int = 5) -> pathlib.Path:
    """Write a TIME_SERIES and its label; return the label's path."""

    np.arange(rows, dtype='>u2').tofile(directory / (product_id + '.DAT'))
    keywords = label_keywords(product_id)
    keywords['^TIME_SERIES'] = product_id + '.DAT'
    obj = ['OBJECT = TIME_SERIES', f'  ROWS = {rows}', '  COLUMNS = 1',
           '  SAMPLING_PARAMETER_UNIT = MILLISECONDS',
           '  SAMPLING_PARAMETER_INTERVAL = 2.000', '  OBJECT = COLUMN',
           '    NAME = PHOTOMETER_COUNTS', '    DATA_TYPE = MSB_UNSIGNED_INTEGER',
           '    BYTES = 2', '  END_OBJECT = COLUMN', 'END_OBJECT = TIME_SERIES']
    return write_label(directory, product_id, keywords, obj)


def write_spectrum(directory: pathlib.Path, *, rows: int = 6) -> pathlib.Path:
    """Write an EUV SPECTRUM of lines 16-31, binned into one, and its label."""

    np.arange(rows, dtype='>u2').tofile(directory / 'EUV2005_001_00_00.DAT')
    keywords = label_keywords('EUV2005_001_00_00')
    keywords['^SPECTRUM'] = 'EUV2005_001_00_00.DAT'
    obj = ['OBJECT = SPECTRUM', f'  ROWS = {rows}', '  COLUMNS = 1',
           '  UL_CORNER_SPATIAL = 16', '  LR_CORNER_SPATIAL = 31', '  BIN_SPATIAL = 16',
           '  UL_CORNER_SPECTRAL = 100', '  LR_CORNER_SPECTRAL = 105',
           '  BIN_SPECTRAL = 1', '  OBJECT = COLUMN', '    NAME = SPECTRUM',
           '    DATA_TYPE = MSB_UNSIGNED_INTEGER', '    BYTES = 2',
           '  END_OBJECT = COLUMN', 'END_OBJECT = SPECTRUM']
    return write_label(directory, 'EUV2005_001_00_00', keywords, obj)

##########################################################################################
# Registration and detection
##########################################################################################


def test_uvis_is_registered_with_oops() -> None:
    assert oops.Host._LOOKUP['Cassini UVIS'] is CassiniUVIS


def test_module_exports() -> None:
    assert uvis.__all__ == ['CassiniUVIS']


@pytest.mark.parametrize(('label', 'expected'), [
    ({'INSTRUMENT_HOST_NAME': 'CASSINI_ORBITER', 'INSTRUMENT_ID': 'UVIS'}, True),
    ({'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER', 'INSTRUMENT_ID': 'UVIS'}, True),
    ({'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER', 'INSTRUMENT_ID': 'VIMS'}, False),
    ({'INSTRUMENT_HOST_NAME': 'GALILEO ORBITER', 'INSTRUMENT_ID': 'UVIS'}, False),
    ({}, False),
], ids=['underscore-host', 'space-host', 'other-instrument', 'other-host', 'empty'])
def test_detection(label: dict[str, str], expected: bool) -> None:
    assert CassiniUVIS._detect_in_pds3(label) is expected

##########################################################################################
# initialize() and _define_frames()
##########################################################################################


def test_initialize_builds_every_fov() -> None:
    CassiniUVIS.initialize()
    expected = {(detector, resolution, lines)
                for (detector, resolution) in uvis._ABBREVS.values()
                for lines in (1, 64)}
    assert set(CassiniUVIS._FOVS) == expected


@pytest.mark.parametrize('lines', [1, 64])
def test_slit_fov(lines: int) -> None:
    CassiniUVIS.initialize()
    fov = CassiniUVIS._FOVS['FUV', 'HIGH_RESOLUTION', lines]
    assert tuple(fov.uv_shape.vals) == (1, lines)
    assert tuple(fov.uv_scale.vals) == pytest.approx(
        (2. * np.radians(SLIT_CROSS_DEG), 2. * np.radians(SLIT_REF_DEG) / lines))


def test_circular_fov() -> None:
    CassiniUVIS.initialize()
    scale = 2. * np.radians(CIRCLE_REF_DEG)
    assert tuple(CassiniUVIS._FOVS['HSP', '', 1].uv_scale.vals) == pytest.approx(
        (scale, scale))


def test_initialize_reads_dated_instrument_kernel(fake_spicedb: FakeSpiceDB) -> None:
    CassiniUVIS.initialize(asof='2008-01-01')
    assert fake_spicedb.named('select_inst')[-1] == (
        (-82,), {'types': 'IK', 'inst': 'UVIS', 'asof': '2008-01-01T00:00:00'})


def test_initialize_rejects_unknown_fov_shape(uvis_kernel: FakeSpiceDB) -> None:
    uvis_kernel.kernel_dict = uvis_ik_dict(shape='POLYGON')
    with pytest.raises(oops.OopsValueError, match='Unrecognized FOV_SHAPE: POLYGON'):
        CassiniUVIS.initialize()


def test_initialize_leaves_kernel_unchanged(uvis_kernel: FakeSpiceDB) -> None:
    CassiniUVIS.initialize()
    assert set(uvis_kernel.kernel_dict['INS']) == set(SPECTRAL_IDS) | set(CIRCULAR_IDS)


def test_reset_clears_state() -> None:
    CassiniUVIS.initialize()
    CassiniUVIS._reset()
    assert not CassiniUVIS._initialized
    assert CassiniUVIS._FOVS == {}
    assert CassiniUVIS._INSTRUMENT_KERNEL is None
    assert not _Cassini.initialized


def test_define_frames_only_once(fake_spice: FakeSpice) -> None:
    CassiniUVIS._define_frames()
    CassiniUVIS._define_frames()
    assert fake_spice.spice_frames == list(uvis._FRAME_NAMES.values())

##########################################################################################
# QUBE
##########################################################################################


def test_one_line_qube(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path))
    assert type(obs) is oops.observation.Pixel
    assert obs.shape == (3, 8)
    assert np.array_equal(obs.data, qube_values(8, 1, 3).reshape(3, 8))
    assert obs.fov is CassiniUVIS._FOVS['FUV', 'HIGH_RESOLUTION', 1]


def test_one_line_qube_subfields(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path))
    assert obs.host == 'Cassini'
    assert obs.instrument == 'UVIS'
    assert obs.detector == 'FUV'
    assert obs.sampling == 'HIGH_RESOLUTION'
    assert obs.product_type == 'QUBE'
    assert obs.line_window == (0, 64)
    assert obs.band_window == (0, 8)
    assert obs.samples == 3
    assert obs.frame == oops.Frame.as_wayframe('CASSINI_UVIS_FUV')


def test_qube_times(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path))
    tstart = julian.tdb_from_iso(START_TIME)
    assert obs.time == approx_time((tstart, tstart + 3 * 2.))


def test_multi_line_qube_window(tmp_path: pathlib.Path) -> None:
    window = {'UL_CORNER_LINE': 8, 'LR_CORNER_LINE': 15, 'LINE_BIN': 2,
              'UL_CORNER_BAND': 2, 'LR_CORNER_BAND': 5, 'BAND_BIN': 2}
    obs = CassiniUVIS.from_file(write_qube(tmp_path, lines=64, window=window))
    assert type(obs) is oops.observation.TimedImage
    assert obs.shape == (4, 3, 2)
    assert tuple(obs.fov.uv_shape.vals) == (1, 4)

    # Binned values fill the start of each window
    full = qube_values(8, 64, 3).swapaxes(0, 1)
    assert np.array_equal(obs.data, full[8:16, :, 2:6][:4, :, :2])


def test_line_window_not_a_multiple_of_line_bin(tmp_path: pathlib.Path) -> None:
    window = {'UL_CORNER_LINE': 8, 'LR_CORNER_LINE': 14, 'LINE_BIN': 2,
              'UL_CORNER_BAND': 0, 'LR_CORNER_BAND': 7, 'BAND_BIN': 1}
    path = write_qube(tmp_path, lines=64, window=window)
    with pytest.raises(oops.host.HostFormatError,
                       match='line window of 7 lines is not a multiple of LINE_BIN 2'):
        CassiniUVIS.from_file(path)


def test_multiple_windows(tmp_path: pathlib.Path) -> None:
    window = {'UL_CORNER_LINE': [0, 32], 'LR_CORNER_LINE': [15, 63],
              'LINE_BIN': [1, 1], 'UL_CORNER_BAND': [0, 4], 'LR_CORNER_BAND': [3, 7],
              'BAND_BIN': [1, 1]}
    observations = CassiniUVIS.from_file(write_qube(tmp_path, lines=64, window=window))
    assert [obs.shape for obs in observations] == [(16, 3, 4), (32, 3, 4)]
    assert [obs.line_window for obs in observations] == [(0, 16), (32, 64)]


def test_enclosed_windows(tmp_path: pathlib.Path) -> None:
    window = {'UL_CORNER_LINE': [0, 32], 'LR_CORNER_LINE': [15, 63],
              'LINE_BIN': [2, 1], 'UL_CORNER_BAND': [0, 4], 'LR_CORNER_BAND': [3, 7],
              'BAND_BIN': [1, 1]}
    obs = CassiniUVIS.from_file(write_qube(tmp_path, lines=64, window=window),
                                enclose=True)
    assert obs.shape == (64, 3, 8)
    assert obs.line_bin == 1


def test_qube_astrometry_reads_no_data(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path)
    (tmp_path / 'FUV2005_001_00_00.DAT').unlink()
    assert not hasattr(CassiniUVIS.from_file(path, astrometry=True), 'data')


def test_fov_override(tmp_path: pathlib.Path) -> None:
    fov = oops.fov.FlatFOV((1.e-3, 1.e-3), (1, 1))
    assert CassiniUVIS.from_file(write_qube(tmp_path), fov=fov).fov is fov

##########################################################################################
# TIME_SERIES and SPECTRUM
##########################################################################################


@pytest.mark.parametrize('detector', ['HSP', 'HDAC'])
def test_time_series(tmp_path: pathlib.Path, detector: str) -> None:
    obs = CassiniUVIS.from_file(write_time_series(tmp_path, detector + '2005_001_00_00'))
    assert type(obs) is oops.observation.Pixel
    assert obs.detector == detector
    assert obs.product_type == 'TIME_SERIES'
    assert obs.shape == (5,)
    assert obs.data.tolist() == [0, 1, 2, 3, 4]
    assert not hasattr(obs, 'sampling')


def test_time_series_cadence(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_time_series(tmp_path))
    tstart = julian.tdb_from_iso(START_TIME)
    assert obs.time == approx_time((tstart, tstart + 5 * 0.002))


def test_time_series_rejects_other_detectors(tmp_path: pathlib.Path) -> None:
    with pytest.raises(oops.host.HostFormatError, match='neither HSP nor HDAC'):
        CassiniUVIS.from_file(write_time_series(tmp_path, 'XYZ2005_001_00_00'))


@pytest.mark.parametrize(('write', 'data_name'), [
    (write_time_series, 'HSP2005_001_00_00.DAT'),
    (write_spectrum, 'EUV2005_001_00_00.DAT'),
], ids=['time-series', 'spectrum'])
def test_astrometry_reads_no_data(tmp_path: pathlib.Path,
                                  write: Callable[[pathlib.Path], pathlib.Path],
                                  data_name: str) -> None:
    path = write(tmp_path)
    (tmp_path / data_name).unlink()
    assert not hasattr(CassiniUVIS.from_file(path, astrometry=True), 'data')


def test_spectrum(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_spectrum(tmp_path))
    assert type(obs) is oops.observation.Pixel
    assert obs.detector == 'EUV'
    assert obs.product_type == 'SPECTRUM'
    assert obs.shape == (6,)
    assert obs.data.tolist() == [0, 1, 2, 3, 4, 5]
    assert obs.line_window == (16, 32)
    assert obs.band_window == (100, 106)
    assert tuple(obs.fov.uv_shape.vals) == (1, 1)


# The frame IDs are those of the Cassini frame kernel, not the instrument codes of the
# UVIS instrument kernel.
_FRAME_CASES: list[tuple[Callable[[pathlib.Path], pathlib.Path], str, int]] = [
    (write_qube, 'CASSINI_UVIS_FUV', -82840),
    (write_spectrum, 'CASSINI_UVIS_EUV', -82842),
    (write_time_series, 'CASSINI_UVIS_HSP', -82844),
    (lambda d: write_time_series(d, 'HDAC2005_001_00_00'), 'CASSINI_UVIS_HDAC', -82845),
]


@pytest.mark.parametrize(('write', 'frame_name', 'frame_id'), _FRAME_CASES,
                         ids=['qube', 'spectrum', 'hsp', 'hdac'])
def test_spice_frame(tmp_path: pathlib.Path,
                     write: Callable[[pathlib.Path], pathlib.Path], frame_name: str,
                     frame_id: int) -> None:
    obs = CassiniUVIS.from_file(write(tmp_path))
    assert obs.spice_frame_name == frame_name
    assert obs.spice_frame_id == frame_id
    # The observation frame is the SPICE frame itself
    assert obs.spice_to_frame is oops.Matrix3.IDENTITY

##########################################################################################
# Options and dispatch
##########################################################################################


@pytest.mark.parametrize(('target_name', 'target'), [('SATURN', 'SATURN'),
                                                     ('STAR', 'NONE')])
def test_target_from_label(tmp_path: pathlib.Path, target_name: str, target: str) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, TARGET_NAME=target_name))
    assert obs.target == target
    assert obs.label_target == target_name
    assert obs.lightsource == 'SUN'


def test_null_target_from_label(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, TARGET_NAME='N/A'))
    assert obs.target == 'NONE'
    assert not hasattr(obs, 'label_target')


def test_clock_counts_from_label(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(
        tmp_path, SPACECRAFT_CLOCK_START_COUNT='1/1483232491.160',
        SPACECRAFT_CLOCK_STOP_COUNT='1/1483232501.160'))
    assert obs.spacecraft_clock_start_count == '1/1483232491.160'
    assert obs.spacecraft_clock_stop_count == '1/1483232501.160'


def test_null_clock_counts_from_label(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, SPACECRAFT_CLOCK_START_COUNT='N/A',
                                           SPACECRAFT_CLOCK_STOP_COUNT='UNK'))
    assert not hasattr(obs, 'spacecraft_clock_start_count')
    assert not hasattr(obs, 'spacecraft_clock_stop_count')


def test_numeric_observation_id(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, OBSERVATION_ID=888))
    assert obs.observation_id == 888
    assert obs.lightsource == 'SUN'


@pytest.mark.parametrize(('obs_id', 'star'), [
    ('UVIS_034RI_ALPVIROCC001_PRIME', 'alf Vir'),
    ('UVIS_034RI_URZETAORIOCC001_PRIME', 'zet Ori'),
    ('UVIS_034RI_205839TI001_PRIME', 'b Cen'),
], ids=['occultation', 'repaired', 'repaired-with-alt-name'])
def test_star_lightsource_from_observation_id(tmp_path: pathlib.Path, obs_id: str,
                                              star: str) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, OBSERVATION_ID=obs_id))
    assert obs.lightsource is oops.lightsource.star_lookup(star)
    assert obs.observation_id == obs_id


def test_star_lightsource_gets_alt_name_from_observation_id(
        tmp_path: pathlib.Path) -> None:
    CassiniUVIS.from_file(write_qube(tmp_path,
                                     OBSERVATION_ID='UVIS_034RI_205839OCC001_PRIME'))
    assert 'SAO 205839' in oops.lightsource.star_lookup('b Cen').alt_names


@pytest.mark.usefixtures('saturn_path')
def test_tracker_follows_label_target(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path), tracker='midtime')
    assert type(oops.Frame.as_primary_frame(obs.frame)) is oops.frame.TrackerFrame


_TWO_WINDOWS = {'UL_CORNER_LINE': [0, 32], 'LR_CORNER_LINE': [15, 63],
                'LINE_BIN': [1, 1], 'UL_CORNER_BAND': [0, 4], 'LR_CORNER_BAND': [3, 7],
                'BAND_BIN': [1, 1]}


@pytest.mark.parametrize(('select', 'windows'), [
    (1, (32, 64)),
    (slice(None, 1), [(0, 16)]),
    ((1,), (32, 64)),
    ((slice(None, 1),), [(0, 16)]),
], ids=['index', 'slice', 'tuple-index', 'tuple-slice'])
def test_select_windows(tmp_path: pathlib.Path, select: Any,
                        windows: tuple[int, int] | list[tuple[int, int]]) -> None:
    path = write_qube(tmp_path, lines=64, window=_TWO_WINDOWS)
    result = CassiniUVIS.from_file(path, select=select)
    if isinstance(result, tuple):
        assert [obs.line_window for obs in result] == windows
    else:
        assert result.line_window == windows


def test_select_single_observation(tmp_path: pathlib.Path) -> None:
    result = CassiniUVIS.from_file(write_time_series(tmp_path), select=slice(None))
    assert [obs.detector for obs in result] == ['HSP']


def test_select_rejects_names(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="unrecognized select name: 'VIS'"):
        CassiniUVIS.from_file(write_qube(tmp_path), select='VIS')


def test_custom_frame(tmp_path: pathlib.Path, fake_spice: FakeSpice) -> None:
    frame = oops.frame.Cmatrix(oops.Matrix3.IDENTITY, oops.Frame.J2000,
                               frame_id='TEST_CMATRIX')
    obs = CassiniUVIS.from_file(write_qube(tmp_path), frame=frame)
    assert obs.frame == frame.wayframe
    assert not _Cassini.CK_LOADED.any()
    assert _Cassini.SPK_LOADED.any()
    assert fake_spice.spice_frames == []


def test_host_from_file_dispatches_to_uvis(tmp_path: pathlib.Path) -> None:
    obs = oops.Host.from_file(write_time_series(tmp_path))
    assert obs.instrument == 'UVIS'

##########################################################################################
# Index detection
##########################################################################################

_INDEX_LABEL = ['PDS_VERSION_ID = PDS3', 'OBJECT = INDEX_TABLE',
                'END_OBJECT = INDEX_TABLE', 'END', '']


@pytest.mark.parametrize(('relpath', 'expected'), [
    ('COUVIS_0001/INDEX/INDEX.LBL', True),
    ('COUVIS_0999_index.lbl', True),
    ('couvis_0001/index/index.lbl', True),
    ('INDEX/INDEX.LBL', None),
], ids=['couvis-directory', 'couvis-file', 'lowercase', 'no-couvis'])
def test_detection_in_index(tmp_path: pathlib.Path, relpath: str,
                            expected: bool | None) -> None:
    path = tmp_path / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\r\n'.join(_INDEX_LABEL))
    assert CassiniUVIS._detect_in_index(Pds3Label(path)) is expected


def test_detection_in_index_without_a_path() -> None:
    assert CassiniUVIS._detect_in_index(Pds3Label(_INDEX_LABEL[:-1])) is None


@pytest.mark.parametrize(('data_set_id', 'expected'), [
    ('CO-S-UVIS-2-CUBE-V1.2', True),
    ('CO-J-UVIS-2-SSB-V1.2', True),
    ('CO-X-UVIS-2-SPEC-V1.2', True),
    ('CO-S-ISSNA/ISSWA-2-EDR-V1.0', False),
    ('GO-J-SSI-2-REDR-V1.0', False),
], ids=['saturn', 'jupiter', 'cruise', 'other-instrument', 'other-mission'])
def test_detection_in_row(data_set_id: str, expected: bool) -> None:
    assert CassiniUVIS._detect_in_row({'DATA_SET_ID': data_set_id}) is expected


def test_detection_in_row_without_data_set_id() -> None:
    assert CassiniUVIS._detect_in_row({}) is False


@pytest.mark.parametrize(('detector', 'label'), [
    ('_detect_in_pds3', {'INSTRUMENT_HOST_NAME': {'AAA', 'BBB'},
                         'INSTRUMENT_ID': 'UVIS'}),
    ('_detect_in_pds3', {'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER',
                         'INSTRUMENT_ID': {'AAA', 'BBB'}}),
    ('_detect_in_row', {'DATA_SET_ID': {'AAA', 'BBB'}}),
], ids=['pds3-host', 'pds3-instrument', 'row-data-set'])
def test_a_detector_declines_a_label_that_gives_a_set(detector: str,
                                                      label: dict[str, Any]) -> None:
    """Another mission's label may give a set where this host expects a string."""

    assert getattr(CassiniUVIS, detector)(label) is False

##########################################################################################
# File subfields, metadata and failures
##########################################################################################


def test_path_attributes(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path)
    obs = CassiniUVIS.from_file(path)
    data = tmp_path / 'FUV2005_001_00_00.DAT'
    assert obs.filepath == FCPath(data)
    assert obs.basename == 'FUV2005_001_00_00.DAT'
    assert obs.image_abspath == data.resolve()
    assert obs.label_abspath == path.resolve()


def test_astrometry_has_no_image_abspath(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path), astrometry=True)
    assert not hasattr(obs, 'image_abspath')


def test_raw_and_merged_metadata(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path, TARGET_DESC='N/A')
    obs = CassiniUVIS.from_file(path)
    times = {'START_TIME': START_TIME, 'STOP_TIME': STOP_TIME}
    assert obs.label_dict == (Pds3Label(path, method='strict', sources=False).as_dict()
                              | times)
    assert 'TARGET_DESC' not in obs.dict
    assert obs.dict['PRODUCT_ID'] == 'FUV2005_001_00_00'


def test_label_time_is_its_text(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, START_TIME='2005-001T00:00:00Z'),
                                astrometry=True)
    assert obs.dict['START_TIME'] == '2005-001T00:00:00Z'


# A time given to a fraction of a millisecond, which the observation keeps
_SUB_MS_TIME = '2005-001T00:00:00.0004'


def test_from_file_time_keeps_every_digit(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path, START_TIME=_SUB_MS_TIME),
                                astrometry=True)
    assert obs.time[0] == approx_time(julian.tdb_from_iso(_SUB_MS_TIME))
    assert obs.dict['START_TIME'] == _SUB_MS_TIME


def test_from_file_mission_phase_is_derived_from_the_time(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path, MISSION_PHASE_NAME='SCIENCE CRUISE')
    obs = CassiniUVIS.from_file(path, astrometry=True)
    assert obs.dict['MISSION_PHASE_NAME'] == 'HUYGENS DESCENT'
    assert obs.label_dict['MISSION_PHASE_NAME'] == 'SCIENCE CRUISE'


def test_from_index_mission_phase_is_derived_from_the_time(
        tmp_path: pathlib.Path) -> None:
    path = write_uvis_index(tmp_path, MISSION_PHASE_NAME=['TOUR'] * 4)
    obs = next(iter(CassiniUVIS.from_index(path)))
    assert obs.dict['MISSION_PHASE_NAME'] == 'HUYGENS DESCENT'


def test_pointing_subfields(tmp_path: pathlib.Path) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path))
    assert obs.ck_object_id == -82000
    assert obs.ck_sclk_id == -82
    assert obs.spice_frame_is_frozen is False


def test_data_file_that_does_not_match_its_label(tmp_path: pathlib.Path) -> None:
    path = write_time_series(tmp_path)
    data = tmp_path / 'HSP2005_001_00_00.DAT'
    data.write_bytes(data.read_bytes()[:-2])
    with pytest.raises(oops.host.HostFormatError,
                       match=re.escape(f'{FCPath(data)} holds 4 values but its label '
                                       'gives 5')):
        CassiniUVIS.from_file(path)


def test_label_without_a_needed_item(tmp_path: pathlib.Path) -> None:
    path = write_time_series(tmp_path)
    path.write_text(path.read_text().replace(f'START_TIME = {START_TIME}', ''))
    with pytest.raises(oops.host.HostFormatError,
                       match=re.escape(f"{path}: KeyError: 'START_TIME'")):
        CassiniUVIS.from_file(path, astrometry=True)


def test_rejects_another_hosts_label(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path, INSTRUMENT_ID='VIMS')
    with pytest.raises(oops.host.WrongHostError, match='not a Cassini UVIS PDS3 label'):
        CassiniUVIS.from_file(path)


def test_rejects_unknown_keywords(tmp_path: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'fast'"):
        CassiniUVIS.from_file(write_qube(tmp_path), fast=True)


# The options are checked when the method is called, before the missing file is read and
# before the host is initialized
@pytest.mark.parametrize('method', ['from_file', 'from_index'])
def test_invalid_pds3_options_before_any_file_is_read(tmp_path: pathlib.Path,
                                                      method: str) -> None:
    with pytest.raises(oops.OopsValueError, match='invalid pds3_options: other'):
        getattr(CassiniUVIS, method)(tmp_path / 'missing.lbl', pds3_options={'other': 1})
    assert not CassiniUVIS._initialized


def test_correct_label_text() -> None:
    text = 'RIGHT_ASCENSION           = 182.089,\nDESCRIPTION = "a, b,"\n'
    assert CassiniUVIS._correct_label_text(text, FCPath('x.LBL')) == (
        'RIGHT_ASCENSION           = 182.089\nDESCRIPTION = "a, b,"\n')


def test_corrects_a_label_that_strict_refuses(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path)
    text = path.read_text().replace('INTEGRATION_DURATION = 2.0',
                                    'INTEGRATION_DURATION = 2.0,')
    path.write_text(text)
    assert CassiniUVIS.from_file(path).dict['INTEGRATION_DURATION'] == 2.

##########################################################################################
# from_index()
##########################################################################################

_FILES = ['DATA/D2005_001/FUV2005_001_00_00.LBL', 'DATA/D2005_001/HSP2005_001_00_00.LBL',
          'DATA/D2005_001/HDAC2005_001_00_00.LBL', 'DATA/D2005_001/EUV2005_001_00_00.LBL']


def write_uvis_index(directory: pathlib.Path, **changes: list[Any]) -> pathlib.Path:
    """Write a four-row UVIS index and its supplement, the supplement in another order;
    return the index label's path. `changes` replace columns of the supplement, their
    values in the order of the index."""

    index = write_table(directory, 'COUVIS_0001_index',
                        {'FILE_NAME': ['/COUVIS_0001/' + name for name in _FILES]})
    order = [3, 2, 1, 0]
    supplement: dict[str, list[Any]] = {
        'VOLUME_ID'                 : ['COUVIS_0001'] * 4,
        'FILE_SPECIFICATION_NAME'   : _FILES,
        'DATA_OBJECT_TYPE'          : ['QUBE', 'TIME_SERIES', 'TIME_SERIES', 'SPECTRUM'],
        'PRODUCT_ID'                : ['FUV2005_001_00_00', 'HSP2005_001_00_00',
                                       'HDAC2005_001_00_00', 'EUV2005_001_00_00'],
        'START_TIME'                : [START_TIME] * 4,
        'STOP_TIME'                 : [STOP_TIME] * 4,
        'TARGET_NAME'               : ['SATURN'] * 4,
        'OBSERVATION_ID'            : ['UVIS_000SA_TEST001_PRIME'] * 4,
        'INTEGRATION_DURATION'      : [2., 2., -999., 2.],
        'SLIT_STATE'                : ['HIGH_RESOLUTION'] * 4,
        'LINE_SAMPLES'              : [3, 5, 6, 1],
        'DWELL_TIME'                : [-999, -999, 2, -999],
        'WINDOW_MINIMUM_LINE_NUMBER': [0, 0, 0, 16],
        'WINDOW_MAXIMUM_LINE_NUMBER': [63, 0, 0, 31],
        'LINE_BINNING_FACTOR'       : [64, 1, 1, 16],
        'MINIMUM_BAND_NUMBER'       : [0, 0, 0, 100],
        'MAXIMUM_BAND_NUMBER'       : [7, 0, 0, 105],
        'BAND_BINNING_FACTOR'       : [1, 1, 1, 1],
    }
    supplement.update(changes)
    write_table(directory, 'COUVIS_0001_supplemental_index',
                {name: [values[k] for k in order]
                 for (name, values) in supplement.items()})
    return index


@pytest.fixture
def index_observations(tmp_path: pathlib.Path) -> list[Any]:
    return list(CassiniUVIS.from_index(write_uvis_index(tmp_path)))


def test_from_index_pairs_rows_by_file(index_observations: list[Any]) -> None:
    assert [obs.product_type for obs in index_observations] == [
        'QUBE', 'TIME_SERIES', 'TIME_SERIES', 'SPECTRUM']


def test_from_index_qube_matches_from_file(tmp_path: pathlib.Path,
                                           index_observations: list[Any]) -> None:
    obs = CassiniUVIS.from_file(write_qube(tmp_path), astrometry=True)
    assert index_observations[0].shape == obs.shape
    assert index_observations[0].time == approx_time(obs.time)


def test_from_index_hsp_cadence(index_observations: list[Any]) -> None:
    tstart = julian.tdb_from_iso(START_TIME)
    assert index_observations[1].time == approx_time((tstart, tstart + 5 * 0.002))


def test_from_index_hdac_cadence(index_observations: list[Any]) -> None:
    tstart = julian.tdb_from_iso(START_TIME)
    assert index_observations[2].time == approx_time((tstart, tstart + 6 * 0.25))


def test_from_index_spectrum(tmp_path: pathlib.Path,
                             index_observations: list[Any]) -> None:
    obs = CassiniUVIS.from_file(write_spectrum(tmp_path), astrometry=True)
    assert index_observations[3].shape == obs.shape
    assert index_observations[3].line_window == obs.line_window


def test_from_index_qube_window_and_binning(tmp_path: pathlib.Path) -> None:
    path = write_uvis_index(tmp_path, WINDOW_MINIMUM_LINE_NUMBER=[8, 0, 0, 16],
                            WINDOW_MAXIMUM_LINE_NUMBER=[39, 0, 0, 31],
                            LINE_BINNING_FACTOR=[4, 1, 1, 16],
                            BAND_BINNING_FACTOR=[2, 1, 1, 1])
    obs = next(CassiniUVIS.from_index(path))
    assert tuple(obs.fov.uv_shape.vals) == (1, 8)


@pytest.mark.parametrize(('line0', 'line1', 'line_bin'), [(0, 63, 64), (20, 20, 1)],
                         ids=['full-extent', 'one-line'])
def test_from_index_spectrum_window(tmp_path: pathlib.Path, line0: int, line1: int,
                                    line_bin: int) -> None:
    # The pixel of a spectrum spans its binned window of the detector lines
    path = write_uvis_index(tmp_path, WINDOW_MINIMUM_LINE_NUMBER=[0, 0, 0, line0],
                            WINDOW_MAXIMUM_LINE_NUMBER=[63, 0, 0, line1],
                            LINE_BINNING_FACTOR=[64, 1, 1, line_bin])
    obs = list(CassiniUVIS.from_index(path))[3]
    (u_scale, v_scale) = CassiniUVIS._FOVS[('EUV', 'HIGH_RESOLUTION', 64)].uv_scale.vals
    assert tuple(obs.fov.uv_scale.vals) == pytest.approx((u_scale, v_scale * line_bin))


def test_from_index_subfields(index_observations: list[Any]) -> None:
    obs = index_observations[0]
    assert obs.filepath == 'COUVIS_0001/' + _FILES[0]
    assert obs.basename == 'FUV2005_001_00_00.LBL'
    assert obs.dict['FILE_NAME'] == '/COUVIS_0001/' + _FILES[0]
    assert 'FILE_NAME_mask' in obs.dict
    assert obs.observation_id == 'UVIS_000SA_TEST001_PRIME'
    assert obs.ck_sclk_id == -82
    assert not hasattr(obs, 'label_dict')


def test_from_index_gives_the_tables_times(tmp_path: pathlib.Path) -> None:
    path = write_uvis_index(tmp_path, START_TIME=['2005-001T00:00:00.000'] * 4,
                            STOP_TIME=['2005-001T00:01:00.000'] * 4)
    obs = next(CassiniUVIS.from_index(path))
    assert obs.dict['START_TIME'] == '2005-001T00:00:00.000'
    assert obs.dict['STOP_TIME'] == '2005-001T00:01:00.000'


def test_from_index_time_keeps_every_digit(tmp_path: pathlib.Path) -> None:
    path = write_uvis_index(tmp_path, START_TIME=[_SUB_MS_TIME] * 4)
    obs = next(CassiniUVIS.from_index(path))
    assert obs.time[0] == approx_time(julian.tdb_from_iso(_SUB_MS_TIME))
    assert obs.dict['START_TIME'] == _SUB_MS_TIME


def test_from_index_needs_its_supplement(tmp_path: pathlib.Path) -> None:
    path = write_uvis_index(tmp_path)
    with pytest.raises(oops.host.HostIndexError,
                       match=re.escape('Cassini UVIS index needs its supplemental '
                                       f'index: {path}')):
        CassiniUVIS.from_index(path, supplement=None)
    assert not CassiniUVIS._initialized


def test_from_index_missing_supplement(tmp_path: pathlib.Path) -> None:
    path = write_uvis_index(tmp_path)
    (tmp_path / 'COUVIS_0001_supplemental_index.lbl').unlink()
    with pytest.raises(FileNotFoundError):
        CassiniUVIS.from_index(path)


def test_from_index_select(tmp_path: pathlib.Path) -> None:
    rows = list(CassiniUVIS.from_index(write_uvis_index(tmp_path), select=0,
                                       filter={'DATA_OBJECT_TYPE': 'SPECTRUM'}))
    assert [obs.detector for obs in rows] == ['EUV']


def test_host_from_index_dispatches_to_uvis(tmp_path: pathlib.Path) -> None:
    observations = oops.Host.from_index(write_uvis_index(tmp_path))
    assert [obs.instrument for obs in observations] == ['UVIS'] * 4

##########################################################################################
# Labels that describe an unsupported product
##########################################################################################


@pytest.mark.parametrize(('old', 'new', 'message'), [
    ('CORE_ITEM_TYPE = MSB_UNSIGNED_INTEGER', 'CORE_ITEM_TYPE = IEEE_REAL',
     'unexpected QUBE data type'),
    ('SUFFIX_ITEMS = (0, 0, 0)', 'SUFFIX_ITEMS = (1, 0, 0)',
     'unexpected QUBE SUFFIX_ITEMS'),
    ('PRODUCT_ID = "FUV', 'PRODUCT_ID = "HSP', 'invalid instrument HSP for QUBE'),
], ids=['data-type', 'suffix', 'detector'])
def test_unsupported_qube(tmp_path: pathlib.Path, old: str, new: str,
                          message: str) -> None:
    path = write_qube(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(oops.host.HostFormatError, match=message):
        CassiniUVIS.from_file(path)


def test_qube_of_unsupported_lines(tmp_path: pathlib.Path) -> None:
    path = write_qube(tmp_path)
    path.write_text(path.read_text().replace('CORE_ITEMS = (8, 1, 3)',
                                             'CORE_ITEMS = (8, 2, 3)'))
    with pytest.raises(oops.host.HostFormatError, match='invalid QUBE lines 2'):
        CassiniUVIS.from_file(path, astrometry=True)


@pytest.mark.parametrize(('old', 'new', 'message'), [
    ('COLUMNS = 1', 'COLUMNS = 2', 'TIME_SERIES with COLUMNS != 1'),
    ('UNIT = MILLISECONDS', 'UNIT = SECONDS', 'TIME_SERIES with unit not ms'),
    ('DATA_TYPE = MSB_UNSIGNED_INTEGER', 'DATA_TYPE = IEEE_REAL',
     'non-standard data type in TIME_SERIES'),
], ids=['columns', 'unit', 'data-type'])
def test_unsupported_time_series(tmp_path: pathlib.Path, old: str, new: str,
                                 message: str) -> None:
    path = write_time_series(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(oops.host.HostFormatError, match=message):
        CassiniUVIS.from_file(path)


@pytest.mark.parametrize(('old', 'new', 'message'), [
    ('COLUMNS = 1', 'COLUMNS = 2', 'SPECTRUM has multiple COLUMNS'),
    ('DATA_TYPE = MSB_UNSIGNED_INTEGER', 'DATA_TYPE = IEEE_REAL',
     'non-standard data type in SPECTRUM'),
    ('PRODUCT_ID = "EUV', 'PRODUCT_ID = "HSP', 'invalid instrument HSP for SPECTRUM'),
], ids=['columns', 'data-type', 'detector'])
def test_unsupported_spectrum(tmp_path: pathlib.Path, old: str, new: str,
                              message: str) -> None:
    path = write_spectrum(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(oops.host.HostFormatError, match=message):
        CassiniUVIS.from_file(path)

##########################################################################################
# Archive files (see conftest.py for what was cut from each)
##########################################################################################

QUBE_LABEL = TEST_FILES / 'FUV2017_001_03_49_edited.LBL'
HDAC_LABEL = TEST_FILES / 'HDAC2017_001_01_32_edited.LBL'
UVIS_INDEX = TEST_FILES / 'COUVIS_0058_index_edited.lbl'

# The products of the rows of the cut-down index, in index order
UVIS_INDEX_PRODUCTS = ['HDAC2017_001_01_32', 'HDAC2017_001_01_33', 'FUV2017_001_03_49',
                       'EUV2017_001_03_49', 'HDAC2017_001_05_29', 'HDAC2017_001_05_30']
UVIS_INDEX_LABELS = [name + '.LBL' for name in UVIS_INDEX_PRODUCTS]

# The subfields that the label and the index row of a product give alike
UVIS_SUBFIELDS = ('detector', 'product_type', 'line_window', 'line_bin', 'band_window',
                  'band_bin', 'samples', 'label_target', 'target', 'lightsource',
                  'spice_frame_name', 'spice_frame_id')

# FUV2017_001_03_49, a QUBE of all 64 lines and 1024 bands and a single sample; the
# target "SOLAR WIND" is no body
QUBE_VALUES = {
    'detector'        : 'FUV',
    'product_type'    : 'QUBE',
    'line_window'     : (0, 64),
    'line_bin'        : 1,
    'band_window'     : (0, 1024),
    'band_bin'        : 1,
    'samples'         : 1,
    'label_target'    : 'SOLAR WIND',
    'target'          : 'NONE',
    'lightsource'     : 'SUN',
    'spice_frame_name': 'CASSINI_UVIS_FUV',
    'spice_frame_id'  : -82840,
    'shape'           : (64, 1, 1024),
    'uv_shape'        : (1, 64),
    'START_TIME'      : '2017-001T03:49:53.166',
    'STOP_TIME'       : '2017-001T06:06:25.041',
}

# HDAC2017_001_01_32, a time series of 480 samples
HDAC_VALUES = {
    'detector'        : 'HDAC',
    'product_type'    : 'TIME_SERIES',
    'line_window'     : None,
    'line_bin'        : None,
    'band_window'     : None,
    'band_bin'        : None,
    'samples'         : 480,
    'label_target'    : 'SOLAR WIND',
    'target'          : 'NONE',
    'lightsource'     : 'SUN',
    'spice_frame_name': 'CASSINI_UVIS_HDAC',
    'spice_frame_id'  : -82845,
    'shape'           : (480,),
    'uv_shape'        : (1, 1),
    'START_TIME'      : '2017-001T01:32:02.094',
    'STOP_TIME'       : '2017-001T01:32:06.094',
}


# The clock readings of the exposures of FUV2017_001_03_49 and HDAC2017_001_01_32, which
# the test clock reads as seconds TDB
QUBE_EXPOSURE_SCLK = {
    'exposure_start_sclk'  : '1/536514662.350',
    'exposure_midtime_sclk': '1/536518758.287',
    'exposure_end_sclk'    : '1/536522854.225',
}
HDAC_EXPOSURE_SCLK = {
    'exposure_start_sclk'  : '1/536506391.278',
    'exposure_midtime_sclk': '1/536506421.278',
    'exposure_end_sclk'    : '1/536506451.278',
}


def uvis_index_row(product: str) -> Any:
    """The observation of the row of the cut-down COUVIS_0058 index for the named
    product."""

    return next(obs for obs in CassiniUVIS.from_index(UVIS_INDEX)
                if obs.basename == product + '.LBL')


def uvis_source(label: pathlib.Path, source: str) -> Any:
    """The observation of the product of an archive label, from the label ('file') or
    from its row of the index ('index')."""

    if source == 'index':
        return uvis_index_row(label.name.removesuffix('_edited.LBL'))
    return CassiniUVIS.from_file(label)


def uvis_values(obs: Any) -> dict[str, Any]:
    """The values that the label and the index row of a product give alike: its
    `UVIS_SUBFIELDS`, its shape, the shape of its FOV, and its start and stop times."""

    values = {name: getattr(obs, name) for name in UVIS_SUBFIELDS}
    values['shape'] = tuple(obs.shape)
    values['uv_shape'] = tuple(obs.fov.uv_shape.vals)
    for key in ('START_TIME', 'STOP_TIME'):
        values[key] = obs.dict[key]
    return values


@pytest.mark.parametrize(('label', 'expected'), [
    (QUBE_LABEL, QUBE_VALUES),
    (HDAC_LABEL, HDAC_VALUES),
], ids=['qube', 'hdac'])
@pytest.mark.parametrize('source', ['file', 'index'])
def test_archive_uvis_values(label: pathlib.Path, expected: dict[str, Any],
                             source: str) -> None:
    """The label and the index row of each product give the same values."""

    assert uvis_values(uvis_source(label, source)) == expected


@pytest.mark.parametrize('source', ['file', 'index'])
def test_archive_uvis_qube_times(source: str) -> None:
    """The QUBE's one sample lasts INTEGRATION_DURATION, 8191.875 s, from START_TIME;
    STOP_TIME is that long after START_TIME."""

    tstart = julian.tdb_from_iso('2017-01-01T03:49:53.166')
    assert uvis_source(QUBE_LABEL, source).time == approx_time((tstart,
                                                               tstart + 8191.875))


@pytest.mark.parametrize('source', ['file', 'index'])
def test_archive_uvis_hdac_times(source: str) -> None:
    """The HDAC samples are 125 ms apart: the label's SAMPLING_PARAMETER_INTERVAL, and
    the row's DWELL_TIME of 1 times 125 ms."""

    tstart = julian.tdb_from_iso('2017-01-01T01:32:02.094')
    assert uvis_source(HDAC_LABEL, source).time == approx_time((tstart,
                                                               tstart + 480 * 0.125))


def test_archive_uvis_hdac_dwell_time() -> None:
    """A row with DWELL_TIME 32 gives samples 4 s apart, as the label's
    SAMPLING_PARAMETER_INTERVAL of 4000 ms does."""

    tstart = julian.tdb_from_iso('2017-01-01T01:33:25.218')
    obs = uvis_index_row('HDAC2017_001_01_33')
    assert obs.time == approx_time((tstart, tstart + 3536 * 4.))


@pytest.mark.parametrize(('label', 'expected'), [
    (QUBE_LABEL, QUBE_EXPOSURE_SCLK),
    (HDAC_LABEL, HDAC_EXPOSURE_SCLK),
], ids=['qube', 'hdac'])
@pytest.mark.parametrize('source', ['file', 'index'])
def test_archive_uvis_exposure_sclk(label: pathlib.Path, expected: dict[str, str],
                                    source: str) -> None:
    """The label and the index row of each product give the clock at the start, middle
    and end of its exposure."""

    assert exposure_sclk(uvis_source(label, source)) == expected


@pytest.mark.parametrize('absent', list(QUBE_EXPOSURE_SCLK))
def test_archive_uvis_exposure_sclk_outside_the_clock_kernel(
        monkeypatch: pytest.MonkeyPatch, absent: str) -> None:
    """A time that the clock kernel does not cover leaves out its subfield alone."""

    refuse_sclk(monkeypatch, QUBE_EXPOSURE_SCLK[absent])
    expected = {name: count for (name, count) in QUBE_EXPOSURE_SCLK.items()
                if name != absent}
    assert exposure_sclk(CassiniUVIS.from_file(QUBE_LABEL)) == expected


def test_archive_uvis_exposure_sclk_follows_a_time_shift() -> None:
    """A time shift of 5 s moves each reading 5 s later."""

    obs = CassiniUVIS.from_file(QUBE_LABEL, timeshift=(5., 'T'))
    assert exposure_sclk(obs) == {
        'exposure_start_sclk'  : '1/536514667.350',
        'exposure_midtime_sclk': '1/536518763.287',
        'exposure_end_sclk'    : '1/536522859.225',
    }


def test_archive_uvis_qube_data() -> None:
    """The QUBE's array is in (line, sample, band) order; its largest count is 420."""

    obs = CassiniUVIS.from_file(QUBE_LABEL)
    assert obs.data.shape == (64, 1, 1024)
    assert obs.data[45, 0, 130] == 420


def test_archive_uvis_hdac_data() -> None:
    """The HDAC array holds the photometer counts."""

    obs = CassiniUVIS.from_file(HDAC_LABEL)
    assert obs.data[:5].tolist() == [52, 282, 311, 235, 253]


def test_archive_uvis_qube_paths() -> None:
    """The file subfields name the data file and the label."""

    obs = CassiniUVIS.from_file(QUBE_LABEL)
    data = TEST_FILES / 'FUV2017_001_03_49_edited.DAT'
    assert obs.filepath == FCPath(data)
    assert obs.basename == 'FUV2017_001_03_49_edited.DAT'
    assert obs.image_url == FCPath(data).absolute().as_posix()
    assert obs.image_abspath == data.resolve()
    assert obs.label_url == FCPath(QUBE_LABEL).absolute().as_posix()
    assert obs.label_abspath == QUBE_LABEL.resolve()


@pytest.mark.parametrize(('source', 'expected'), [
    ('file', 210564),
    ('index', 'UVIS_255SW_IPHSURVEY003_RIDER'),
])
def test_archive_uvis_observation_id(source: str, expected: Any) -> None:
    """The label gives OBSERVATION_ID as a number, the supplement as the name."""

    assert uvis_source(QUBE_LABEL, source).observation_id == expected


def test_archive_uvis_creation_date() -> None:
    """The label's PRODUCT_CREATION_TIME, a date alone, is its text."""

    assert CassiniUVIS.from_file(QUBE_LABEL).dict['PRODUCT_CREATION_TIME'] == '2017-355'


def test_archive_uvis_index_pairs_rows_by_product() -> None:
    """Each index row, in index order, gets the supplement row of its own product,
    which lists them in another order: the index's FILE_NAME and the supplement's
    FILE_SPECIFICATION_NAME, which gives `basename`, name the same product."""

    rows = list(CassiniUVIS.from_index(UVIS_INDEX))
    assert [obs.dict['FILE_NAME'] for obs in rows] == [
        f'/COUVIS_0058/DATA/D2017_001/{name}.LBL' for name in UVIS_INDEX_PRODUCTS]
    assert [obs.basename for obs in rows] == UVIS_INDEX_LABELS


def test_archive_uvis_index_row_paths() -> None:
    """A row names its label by the volume and the path in it, and nothing else."""

    obs = uvis_index_row('FUV2017_001_03_49')
    assert obs.filepath == 'COUVIS_0058/DATA/D2017_001/FUV2017_001_03_49.LBL'
    assert {'image_url', 'image_abspath', 'label_url', 'label_abspath'} & set(
        obs.subfields) == set()


def test_archive_uvis_host_from_file() -> None:
    """oops.Host.from_file reads the QUBE's label with the UVIS host."""

    assert oops.Host.from_file(QUBE_LABEL).basename == 'FUV2017_001_03_49_edited.DAT'


def test_archive_uvis_host_from_index() -> None:
    """oops.Host.from_index reads the cut-down index with the UVIS host."""

    rows = oops.Host.from_index(UVIS_INDEX)
    assert [obs.basename for obs in rows] == UVIS_INDEX_LABELS

##########################################################################################
