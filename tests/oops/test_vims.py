##########################################################################################
# tests/oops/test_vims.py
##########################################################################################
"""Tests for the Cassini VIMS host, host_cassini.oops.vims."""

import pathlib
import re
from typing import Any

import cspyce
import julian
import numpy as np
import oops
import pytest
from conftest import (approx_time, TEST_FILES, FakeSpice, FakeSpiceDB, exposure_sclk,
                      pds3_lines, refuse_sclk, write_table)
from filecache import FCPath
from oops.host import HostFormatError, HostIndexError, WrongHostError
from pdsparser import Pds3Label

import host_cassini.oops.vims as vims
from host_cassini.oops._cassini import _Cassini
from host_cassini.oops.vims     import CassiniVIMS

START_TIME = '2005-01-01T00:00:00.000'
STOP_TIME = '2005-01-01T00:00:10.000'
RECORD_BYTES = 512
BAND_SUFFIX_NAME = ['X_SCAN_DRIVE_CURRENT', 'Z_SCAN_DRIVE_CURRENT',
                    'X_SCAN_MIRROR_POSITION', 'Z_SCAN_MIRROR_POSITION']
SAMPLE_SUFFIX_ITEMS = 1
BAND_SUFFIX_ITEMS = 4
VIS_BANDS = 96


def vims_keywords(**changes: Any) -> dict[str, Any]:
    """The label keywords that the VIMS host reads, for a 4x2 image of Saturn."""

    keywords = {
        'INSTRUMENT_HOST_NAME'     : 'CASSINI ORBITER',
        'INSTRUMENT_ID'            : 'VIMS',
        'TARGET_NAME'              : 'SATURN',
        'OBSERVATION_ID'           : 'VIMS_000SA_TEST001_PRIME',
        'START_TIME'               : START_TIME,
        'STOP_TIME'                : STOP_TIME,
        'OVERWRITTEN_CHANNEL_FLAG' : 'OFF',
        'INSTRUMENT_MODE_ID'       : 'IMAGE',
        'INTERFRAME_DELAY_DURATION': 520.,
        'INTERLINE_DELAY_DURATION' : 400.,
        'POWER_STATE_FLAG'         : ['ON', 'ON'],
        'EXPOSURE_DURATION'        : [100., 1000.],
        'X_OFFSET'                 : 31,
        'Z_OFFSET'                 : 32,
        'SWATH_WIDTH'              : 4,
        'SWATH_LENGTH'             : 2,
        'PACKING_FLAG'             : 'OFF',
        'SAMPLING_MODE_ID'         : ['NORMAL', 'NORMAL'],
    }
    keywords.update(changes)
    return keywords


def cube_core(samples: int, bands: int, lines: int) -> np.ndarray:
    """Distinct core values in (line, sample, band) order."""

    values = np.arange(lines * bands * samples) % 4000
    return values.reshape(lines, bands, samples).swapaxes(1, 2)


def cube_bytes(samples: int, bands: int, lines: int,
               backplanes: np.ndarray | None = None, *, core_dtype: str = '>i2',
               suffix_dtype: str = '>i4',
               sample_suffix_items: int = SAMPLE_SUFFIX_ITEMS) -> bytes:
    """A cube with sample suffixes and band suffixes, as VIMS writes it.

    The core is written as `core_dtype` and the suffixes as `suffix_dtype`. The band
    suffixes are zero, four of them, unless `backplanes` gives their values in
    (backplane, line, sample) order.
    """

    core = cube_core(samples, bands, lines)
    if backplanes is None:
        backplanes = np.zeros((BAND_SUFFIX_ITEMS, lines, samples), dtype='int32')
    chunks = []
    for line in range(lines):
        for band in range(bands):
            chunks.append(core[line, :, band].astype(core_dtype).tobytes())
            chunks.append(np.zeros(sample_suffix_items, dtype=suffix_dtype).tobytes())
        for backplane in backplanes[:, line, :]:
            chunks.append(backplane.astype(suffix_dtype).tobytes())
            chunks.append(np.zeros(sample_suffix_items, dtype=suffix_dtype).tobytes())
    return b''.join(chunks)


def write_pds3_cube(directory: pathlib.Path, *, samples: int = 4, bands: int = 352,
                    lines: int = 2, suffix_names: list[str] = BAND_SUFFIX_NAME,
                    backplanes: np.ndarray | None = None,
                    **changes: Any) -> pathlib.Path:
    """Write a detached PDS3 label and its cube; return the label's path.

    The cube's band suffixes are named `suffix_names` and hold `backplanes`, as
    :func:`cube_bytes` describes.
    """

    if backplanes is None:
        backplanes = np.zeros((len(suffix_names), lines, samples), dtype='int32')
    data = cube_bytes(samples, bands, lines, backplanes)
    (directory / 'v0000000001_1.qub').write_bytes(bytes(RECORD_BYTES) + data)

    text = ['PDS_VERSION_ID = PDS3', 'RECORD_TYPE = FIXED_LENGTH',
            f'RECORD_BYTES = {RECORD_BYTES}',
            f'FILE_RECORDS = {1 + len(data) // RECORD_BYTES}',
            '^QUBE = ("v0000000001_1.qub", 2)']
    text += pds3_lines(vims_keywords(**changes))
    text += ['OBJECT = SPECTRAL_QUBE', '  AXES = 3', '  AXIS_NAME = (SAMPLE, BAND, LINE)',
             f'  CORE_ITEMS = ({samples}, {bands}, {lines})',
             f'  SUFFIX_ITEMS = ({SAMPLE_SUFFIX_ITEMS}, {len(suffix_names)}, 0)']
    text += pds3_lines({'BAND_SUFFIX_NAME': suffix_names}, indent='  ')
    text += ['END_OBJECT = SPECTRAL_QUBE', 'END', '']
    path = directory / 'v0000000001_1.lbl'
    path.write_text('\r\n'.join(text))
    return path


def write_isis_cube(directory: pathlib.Path, *, samples: int = 4, bands: int = 352,
                    lines: int = 2, **changes: Any) -> pathlib.Path:
    """Write an ISIS cube, whose attached label describes it in a QUBE object."""

    label_records = 8
    keywords = vims_keywords(**changes)
    keywords['PACKING'] = keywords.pop('PACKING_FLAG')

    text = ['CCSD3ZF0000100000001NJPL3IF0PDS200000001 = SFDU_LABEL',
            'RECORD_TYPE = FIXED_LENGTH', f'RECORD_BYTES = {RECORD_BYTES}',
            f'^QUBE = {label_records + 1}', 'OBJECT = QUBE', '  AXES = 3',
            '  AXIS_NAME = (SAMPLE, BAND, LINE)',
            f'  CORE_ITEMS = ({samples}, {bands}, {lines})', '  CORE_ITEM_BYTES = 2',
            '  CORE_ITEM_TYPE = SUN_INTEGER',
            f'  SUFFIX_ITEMS = ({SAMPLE_SUFFIX_ITEMS}, {BAND_SUFFIX_ITEMS}, 0)',
            '  SAMPLE_SUFFIX_ITEM_TYPE = SUN_INTEGER']
    text += pds3_lines({'BAND_SUFFIX_NAME': BAND_SUFFIX_NAME, **keywords}, indent='  ')
    text += ['END_OBJECT = QUBE', 'END', '']
    header = '\r\n'.join(text).encode('ascii')
    assert len(header) <= label_records * RECORD_BYTES

    path = directory / 'v0000000001_1.qub'
    path.write_bytes(header.ljust(label_records * RECORD_BYTES)
                     + cube_bytes(samples, bands, lines))
    return path


Observations = tuple[oops.Observation, oops.Observation]


def index_row(**changes: Any) -> dict[str, Any]:
    """A merged index and supplemental index row for the cube of `vims_keywords()`."""

    keywords = vims_keywords()
    row = {name: keywords[name]
           for name in ('TARGET_NAME', 'OBSERVATION_ID', 'START_TIME',
                        'INSTRUMENT_MODE_ID', 'SWATH_WIDTH', 'SWATH_LENGTH',
                        'OVERWRITTEN_CHANNEL_FLAG', 'PACKING_FLAG',
                        'INTERFRAME_DELAY_DURATION', 'INTERLINE_DELAY_DURATION',
                        'X_OFFSET', 'Z_OFFSET')}
    (row['IR_POWER_STATE_FLAG'], row['VIS_POWER_STATE_FLAG']) = (
        keywords['POWER_STATE_FLAG'])
    (row['IR_EXPOSURE'], row['VIS_EXPOSURE']) = keywords['EXPOSURE_DURATION']
    (row['IR_SAMPLING_MODE_ID'], row['VIS_SAMPLING_MODE_ID']) = (
        keywords['SAMPLING_MODE_ID'])
    row.update({'VOLUME_ID': 'COVIMS_0001', 'FILE_NAME': 'v0000000001_1.qub',
                'FILE_SPECIFICATION_NAME': 'data/2005001T000000/v0000000001_1.lbl',
                'STOP_TIME': STOP_TIME})
    row.update(changes)
    return row


@pytest.fixture
def image_pair(tmp_path: pathlib.Path) -> Observations:
    """The (VIS, IR) observations of a 4x2 image cube."""

    (vis, ir) = CassiniVIMS.from_file(write_pds3_cube(tmp_path))
    assert vis is not None
    assert ir is not None
    return (vis, ir)

##########################################################################################
# Registration and detection
##########################################################################################


def test_vims_is_registered_with_oops() -> None:
    assert oops.Host._LOOKUP['Cassini VIMS'] is CassiniVIMS


def test_module_exports() -> None:
    assert vims.__all__ == ['CassiniVIMS']


@pytest.mark.parametrize(('label', 'expected'), [
    ({'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER', 'INSTRUMENT_ID': 'VIMS'}, True),
    ({'QUBE': {'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER', 'INSTRUMENT_ID': 'VIMS'}},
     True),
    ({'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER', 'INSTRUMENT_ID': 'ISSNA'}, False),
    ({'INSTRUMENT_HOST_NAME': 'GALILEO ORBITER', 'INSTRUMENT_ID': 'VIMS'}, False),
    ({'QUBE': {'CORE_ITEMS': [1, 2, 3]}}, False),
    ({}, False),
], ids=['pds3', 'isis', 'other-instrument', 'other-host', 'other-qube', 'empty'])
def test_detection(label: dict[str, Any], expected: bool) -> None:
    assert CassiniVIMS._detect_in_pds3(label) is expected

##########################################################################################
# initialize() and _define_frames()
##########################################################################################


def test_initialize_furnishes_instrument_kernel(fake_spicedb: FakeSpiceDB) -> None:
    CassiniVIMS.initialize()
    assert fake_spicedb.named('select_inst')[-1][1]['inst'] == 'VIMS'


def test_initialize_reads_dated_instrument_kernel(fake_spicedb: FakeSpiceDB) -> None:
    CassiniVIMS.initialize(asof='2008-01-01')
    assert fake_spicedb.named('select_inst')[-1] == (
        (-82,), {'types': 'IK', 'inst': 'VIMS', 'asof': '2008-01-01T00:00:00'})


def test_initialize_ignores_later_calls(fake_spicedb: FakeSpiceDB) -> None:
    CassiniVIMS.initialize()
    count = len(fake_spicedb.calls)
    CassiniVIMS.initialize(spk='predicted')
    assert len(fake_spicedb.calls) == count


def test_reset_clears_state() -> None:
    CassiniVIMS.initialize()
    CassiniVIMS._reset()
    assert not CassiniVIMS._initialized
    assert not _Cassini.initialized


def test_define_frames_only_once(fake_spice: FakeSpice) -> None:
    CassiniVIMS._define_frames()
    CassiniVIMS._define_frames()
    assert fake_spice.spice_frames == ['CASSINI_VIMS_V', 'CASSINI_VIMS_IR',
                                       'CASSINI_VIMS_IR_SOL']

##########################################################################################
# from_file()
##########################################################################################


def test_image_observation_types(image_pair: Observations) -> None:
    assert [type(obs) for obs in image_pair] == [oops.observation.TimedImage,
                                                 oops.observation.TimedImage]


def test_image_data(image_pair: Observations) -> None:
    (vis, ir) = image_pair
    core = cube_core(4, 352, 2)
    assert np.array_equal(vis.data, core[:, :, :VIS_BANDS])
    assert np.array_equal(ir.data, core[:, :, VIS_BANDS:])


def test_image_subfields(image_pair: Observations) -> None:
    (vis, ir) = image_pair
    assert [obs.detector for obs in image_pair] == ['VIS', 'IR']
    assert [obs.sampling for obs in image_pair] == ['NORMAL', 'NORMAL']
    assert {obs.host for obs in image_pair} == {'Cassini'}
    assert {obs.instrument for obs in image_pair} == {'VIMS'}
    assert {obs.basename for obs in image_pair} == {'v0000000001_1.qub'}
    assert vis.dict is ir.dict


def test_image_frames(image_pair: Observations) -> None:
    (vis, ir) = image_pair
    assert vis.frame == oops.Frame.as_wayframe('CASSINI_VIMS_V')
    assert ir.frame == oops.Frame.as_wayframe('CASSINI_VIMS_IR')
    # Each observation frame is the SPICE frame itself
    assert vis.spice_to_frame is oops.Matrix3.IDENTITY
    assert ir.spice_to_frame is oops.Matrix3.IDENTITY


def test_image_fovs(image_pair: Observations) -> None:
    (vis, ir) = image_pair
    assert tuple(vis.fov.uv_shape.vals) == (4, 2)
    assert tuple(ir.fov.uv_shape.vals) == (4, 2)
    assert tuple(ir.fov.uv_scale.vals) == pytest.approx((0.495e-3, 0.495e-3))
    assert tuple(vis.fov.uv_scale.vals) == pytest.approx((0.506e-3, 0.506e-3))


def test_image_times(image_pair: Observations) -> None:
    (vis, ir) = image_pair
    tstart = julian.tdb_from_iso(START_TIME)
    assert vis.time[0] == approx_time(tstart)
    assert ir.time[0] == approx_time(tstart)


def test_image_metadata(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, TARGET_DESC='N/A')
    (vis, _) = CassiniVIMS.from_file(path)
    times = {'START_TIME': START_TIME, 'STOP_TIME': STOP_TIME}
    assert vis.label_dict == (Pds3Label(path, method='strict', sources=False).as_dict()
                              | times)
    assert 'TARGET_DESC' not in vis.dict
    assert vis.dict['SPECTRAL_QUBE']['CORE_NAME'] == 'RAW DATA NUMBER'
    assert not hasattr(vis, 'header_dict')


def test_from_file_leaves_parsed_label_unchanged(tmp_path: pathlib.Path) -> None:
    label = Pds3Label(write_pds3_cube(tmp_path), method='fast')
    CassiniVIMS.from_file(label)
    assert 'QUBE' not in label.dict
    assert 'CORE_NAME' not in label.dict['SPECTRAL_QUBE']


def test_isis_cube(tmp_path: pathlib.Path) -> None:
    (vis, ir) = CassiniVIMS.from_file(write_isis_cube(tmp_path))
    core = cube_core(4, 352, 2)
    assert np.array_equal(vis.data, core[:, :, :VIS_BANDS])
    assert np.array_equal(ir.data, core[:, :, VIS_BANDS:])
    assert ir.header_dict['QUBE']['PACKING'] == 'OFF'
    assert ir.observation_id == 'VIMS_000SA_TEST001_PRIME'
    assert ir.image_abspath == (tmp_path / 'v0000000001_1.qub').resolve()
    assert not hasattr(ir, 'label_dict')


def test_isis_cube_metadata_at_top_level(tmp_path: pathlib.Path) -> None:
    (_, ir) = CassiniVIMS.from_file(write_isis_cube(tmp_path))
    assert ir.dict['TARGET_NAME'] == 'SATURN'
    assert ir.dict['START_TIME'] == ir.header_dict['QUBE']['START_TIME']


def test_isis_cube_time_in_an_object_is_its_text(tmp_path: pathlib.Path) -> None:
    (_, ir) = CassiniVIMS.from_file(write_isis_cube(tmp_path))
    assert ir.header_dict['QUBE']['START_TIME'] == START_TIME


def test_astrometry_reads_no_data(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path)
    (tmp_path / 'v0000000001_1.qub').unlink()
    (vis, ir) = CassiniVIMS.from_file(path, astrometry=True)
    assert not hasattr(vis, 'data')
    assert not hasattr(ir, 'data')


@pytest.mark.parametrize(('power', 'active'), [(['ON', 'OFF'], [False, True]),
                                               (['OFF', 'ON'], [True, False])],
                         ids=['vis-off', 'ir-off'])
def test_inactive_channel(tmp_path: pathlib.Path, power: list[str],
                          active: list[bool]) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path, POWER_STATE_FLAG=power))
    assert [obs is not None for obs in pair] == active


@pytest.mark.parametrize('changes', [{'TARGET_NAME': 'SUN'},
                                     {'OBSERVATION_ID': 'VIMS_000SA_SOLAR_SOL'}],
                         ids=['sun-target', 'sol-observation'])
def test_solar_port_frame(tmp_path: pathlib.Path, changes: dict[str, Any]) -> None:
    (_, ir) = CassiniVIMS.from_file(write_pds3_cube(tmp_path, **changes))
    assert ir.frame == oops.Frame.as_wayframe('CASSINI_VIMS_IR_SOL')


def test_single_line(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, lines=1, SWATH_LENGTH=1)
    (vis, ir) = CassiniVIMS.from_file(path)
    assert type(vis) is oops.observation.Slit1D
    assert type(ir) is oops.observation.RasterSlit1D
    assert vis.data.shape == (4, VIS_BANDS)
    assert ir.data.shape == (4, 256)


def test_point(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, samples=2, lines=1, SWATH_WIDTH=1, SWATH_LENGTH=1,
                           POWER_STATE_FLAG=['ON', 'OFF'])
    (vis, ir) = CassiniVIMS.from_file(path)
    assert vis is None
    assert type(ir) is oops.observation.Pixel
    assert ir.data.shape == (2, 256)


def test_point_with_vis_on(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, samples=2, lines=1, SWATH_WIDTH=1, SWATH_LENGTH=1)
    (vis, ir) = CassiniVIMS.from_file(path)
    assert type(vis) is oops.observation.Pixel
    assert vis.data.shape == (2, 96)
    assert vis.cadence.shape == (2,)
    assert vis.time[0] == approx_time(ir.time[0])
    assert vis.cadence.texp == pytest.approx(1. * vims._TIME_FACTOR)


def test_point_with_ir_off(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, samples=2, lines=1, SWATH_WIDTH=1, SWATH_LENGTH=1,
                           POWER_STATE_FLAG=['OFF', 'ON'])
    (vis, ir) = CassiniVIMS.from_file(path)
    assert ir is None
    assert type(vis) is oops.observation.Pixel
    assert vis.data.shape == (2, 96)


def test_vis_off_tolerates_placeholder_exposure(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, POWER_STATE_FLAG=['ON', 'OFF'],
                           EXPOSURE_DURATION=[100., -999.])
    (vis, ir) = CassiniVIMS.from_file(path)
    assert vis is None
    assert type(ir) is oops.observation.TimedImage


def test_unsupported_shape(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, lines=1, SWATH_WIDTH=2, SWATH_LENGTH=2)
    with pytest.raises(HostFormatError, match='unsupported VIMS format'):
        CassiniVIMS.from_file(path, astrometry=True)


@pytest.mark.parametrize(('changes', 'message'), [
    ({'bands': 100}, 'unrecognized band axis size 100 in '),
    ({'SWATH_WIDTH': 3, 'SWATH_LENGTH': 1}, 'mismatched array shape and size in '),
    ({'lines': 4, 'SWATH_WIDTH': 2, 'SWATH_LENGTH': 2}, 'invalid SWATH_LENGTH 2 in '),
], ids=['band-count', 'frame-size', 'swath-length'])
def test_invalid_cube_shape(tmp_path: pathlib.Path, changes: dict[str, Any],
                            message: str) -> None:
    path = write_pds3_cube(tmp_path, **changes)
    with pytest.raises(HostFormatError, match=message):
        CassiniVIMS.from_file(path, astrometry=True)


@pytest.mark.parametrize(('bands', 'power', 'channel'), [
    (256, ['ON', 'OFF'], 1),
    (96, ['OFF', 'ON'], 0),
], ids=['ir-only', 'vis-only'])
def test_cube_of_one_channel(tmp_path: pathlib.Path, bands: int, power: list[str],
                             channel: int) -> None:
    path = write_pds3_cube(tmp_path, bands=bands, POWER_STATE_FLAG=power)
    pair = CassiniVIMS.from_file(path)
    assert np.array_equal(pair[channel].data, cube_core(4, bands, 2))


def test_packed_one_line_frames(tmp_path: pathlib.Path) -> None:
    # Two one-line frames of four samples become one frame of two lines, whose lines
    # are a frame apart
    path = write_pds3_cube(tmp_path, SWATH_WIDTH=4, SWATH_LENGTH=1)
    (vis, _) = CassiniVIMS.from_file(path, astrometry=True)
    assert vis.cadence.min_tstride == pytest.approx((1. + 0.52) * vims._TIME_FACTOR)


@pytest.mark.parametrize(('power', 'off'), [
    (['ON', 'OFF'], [True, False]),
    (['OFF', 'ON'], [False, True]),
], ids=['vis-off', 'ir-off'])
def test_single_line_with_a_channel_off(tmp_path: pathlib.Path, power: list[str],
                                        off: list[bool]) -> None:
    path = write_pds3_cube(tmp_path, lines=1, SWATH_LENGTH=1, POWER_STATE_FLAG=power)
    pair = CassiniVIMS.from_file(path, astrometry=True)
    assert [obs is None for obs in pair] == off


def test_vis_high_resolution_fov(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, SAMPLING_MODE_ID=['NORMAL', 'HI-RES'])
    (vis, _) = CassiniVIMS.from_file(path, astrometry=True)
    assert tuple(vis.fov.uv_scale.vals) == pytest.approx(
        tuple(vims._VIS_HIRES_SCALE.vals))


def test_full_swath_vis_fov(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, samples=64, lines=64, bands=96, SWATH_WIDTH=64,
                           SWATH_LENGTH=64, POWER_STATE_FLAG=['OFF', 'ON'])
    (vis, _) = CassiniVIMS.from_file(path, astrometry=True)
    assert vis.fov is vims._VIS_FULL_FOV


def test_misaligned_suffix(tmp_path: pathlib.Path) -> None:
    label = {'SPECTRAL_QUBE': {'CORE_ITEMS': (1, 256, 1), 'SUFFIX_ITEMS': (0, 1)},
             'RECORD_BYTES': 512}
    path = tmp_path / 'cube.qub'
    with pytest.raises(HostFormatError,
                       match=re.escape(f'misaligned array elements in {path}')):
        CassiniVIMS._load_data_and_times(path, 0, label)


def load_cube(directory: pathlib.Path, *, core_type: str = 'SUN_INTEGER',
              core_dtype: str = '>i2', suffix_types: dict[str, Any] | None = None,
              suffix_dtype: str = '>i4', sample_suffix_items: int = 1,
              ) -> tuple[np.ndarray, np.ndarray | None]:
    """Write a 4 x 8 x 2 cube with time backplanes of whole seconds from 1000 and read it
    with `CassiniVIMS._load_data_and_times`.

    The core is written as `core_dtype` and described as `core_type`; the suffixes are
    written as `suffix_dtype` and described by `suffix_types`, a dictionary of the
    SAMPLE_SUFFIX_ITEM_TYPE and BAND_SUFFIX_ITEM_TYPE items.
    """

    seconds = 1000 + np.arange(8).reshape(2, 4)
    path = directory / 'cube.qub'
    path.write_bytes(cube_bytes(4, 8, 2, time_backplanes(seconds), core_dtype=core_dtype,
                                suffix_dtype=suffix_dtype,
                                sample_suffix_items=sample_suffix_items))
    qube = {'CORE_ITEMS': (4, 8, 2), 'CORE_ITEM_BYTES': np.dtype(core_dtype).itemsize,
            'CORE_ITEM_TYPE': core_type, 'SUFFIX_ITEMS': (sample_suffix_items, 2, 0),
            'BAND_SUFFIX_NAME': _TIME_SUFFIXES, **(suffix_types or {})}
    label = {'SPECTRAL_QUBE': qube, 'RECORD_BYTES': RECORD_BYTES}
    result: tuple[np.ndarray, np.ndarray | None] = CassiniVIMS._load_data_and_times(
        FCPath(path), 0, label)
    return result


@pytest.mark.parametrize(('core_type', 'core_dtype'), [
    ('PC_INTEGER', '<i2'),
    ('MSB_UNSIGNED_INTEGER', '>u2'),
    ('PC_REAL', '<f4'),
], ids=['little-endian', 'unsigned', 'real'])
def test_load_core_types(tmp_path: pathlib.Path, core_type: str, core_dtype: str) -> None:
    (data, _) = load_cube(tmp_path, core_type=core_type, core_dtype=core_dtype)
    assert np.array_equal(data, cube_core(4, 8, 2))


@pytest.mark.parametrize(('suffix_types', 'suffix_dtype', 'sample_suffix_items'), [
    ({'SAMPLE_SUFFIX_ITEM_TYPE': 'PC_INTEGER'}, '<i4', 1),
    ({'SAMPLE_SUFFIX_ITEM_TYPE': 'SUN_UNSIGNED_INTEGER'}, '>u4', 1),
    ({'SAMPLE_SUFFIX_ITEM_TYPE': 'SUN_REAL'}, '>f4', 1),
    ({'SAMPLE_SUFFIX_ITEM_TYPE': ['SUN_INTEGER', 'SUN_INTEGER']}, '>i4', 1),
    ({'BAND_SUFFIX_ITEM_TYPE': 'PC_INTEGER'}, '<i4', 0),
], ids=['little-endian', 'unsigned', 'real', 'list', 'band-suffix-type'])
def test_load_suffix_types(tmp_path: pathlib.Path, suffix_types: dict[str, Any],
                           suffix_dtype: str, sample_suffix_items: int) -> None:
    (_, times) = load_cube(tmp_path, suffix_types=suffix_types, suffix_dtype=suffix_dtype,
                           sample_suffix_items=sample_suffix_items)
    assert times == approx_time(1000 + np.arange(8).reshape(2, 4))


@pytest.mark.parametrize(('kwargs', 'message'), [
    ({'core_type': 'VAX_INTEGER'}, 'unrecognized CORE_ITEM_TYPE VAX_INTEGER in '),
    ({'core_type': 'SUN_CHARACTER'}, 'unrecognized CORE_ITEM_TYPE SUN_CHARACTER in '),
    ({'suffix_types': {'SAMPLE_SUFFIX_ITEM_TYPE': 'VAX_INTEGER'}},
     'unrecognized suffix item type VAX_INTEGER in '),
    ({'suffix_types': {'SAMPLE_SUFFIX_ITEM_TYPE': 'SUN_CHARACTER'}},
     'unrecognized suffix item type SUN_CHARACTER in '),
], ids=['core-byte-order', 'core-type', 'suffix-byte-order', 'suffix-type'])
def test_load_unrecognized_types(tmp_path: pathlib.Path, kwargs: dict[str, Any],
                                 message: str) -> None:
    with pytest.raises(HostFormatError, match=message):
        load_cube(tmp_path, **kwargs)


def test_from_index_requires_supplement() -> None:
    with pytest.raises(HostIndexError,
                       match=re.escape('Cassini VIMS index needs its supplemental index: '
                                       'INDEX.LBL')):
        CassiniVIMS.from_index('INDEX.LBL', supplement=None)
    assert not CassiniVIMS._initialized


@pytest.mark.parametrize(('key', 'expected'), [
    ('POWER_STATE_FLAG', ('ON', 'ON')),
    ('EXPOSURE_DURATION', (100., 1000.)),
    ('SAMPLING_MODE_ID', ('NORMAL', 'NORMAL')),
])
def test_label_from_index_row_pairs_channels(key: str, expected: tuple[Any, Any]) -> None:
    assert CassiniVIMS._label_from_index_row(index_row())[key] == expected


def test_label_from_index_row_core_items() -> None:
    label = CassiniVIMS._label_from_index_row(index_row())
    assert label['SPECTRAL_QUBE']['CORE_ITEMS'] == (4, 352, 2)
    assert label['QUBE'] is label['SPECTRAL_QUBE']


@pytest.mark.parametrize(('mode', 'core_items'), [
    ('POINT', (1, 352, 64)),
    ('OCCULTATION', (64, 352, 64)),
])
def test_label_from_index_row_full_buffer(mode: str,
                                          core_items: tuple[int, int, int]) -> None:
    row = index_row(INSTRUMENT_MODE_ID=mode, SWATH_WIDTH=1, SWATH_LENGTH=1)
    assert CassiniVIMS._label_from_index_row(row)['QUBE']['CORE_ITEMS'] == core_items


def test_from_index_gives_the_tables_times() -> None:
    row = index_row(START_TIME='2005-001T00:00:00.000', STOP_TIME='2005-001T00:00:10.000')
    [(_, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert ir.dict['START_TIME'] == '2005-001T00:00:00.000'
    assert ir.dict['STOP_TIME'] == '2005-001T00:00:10.000'


# A time given to a fraction of a millisecond, which the observation keeps
_SUB_MS_TIME = '2005-001T00:00:00.0004'


def test_from_index_time_keeps_every_digit() -> None:
    [(_, ir)] = CassiniVIMS.from_index('INDEX.LBL',
                                       row_dicts=[index_row(START_TIME=_SUB_MS_TIME)])
    assert ir.time[0] == approx_time(julian.tdb_from_iso(_SUB_MS_TIME))
    assert ir.dict['START_TIME'] == _SUB_MS_TIME


def test_from_file_time_keeps_every_digit(tmp_path: pathlib.Path) -> None:
    (_, ir) = CassiniVIMS.from_file(write_pds3_cube(tmp_path, START_TIME=_SUB_MS_TIME),
                                    astrometry=True)
    assert ir.time[0] == approx_time(julian.tdb_from_iso(_SUB_MS_TIME))
    assert ir.dict['START_TIME'] == _SUB_MS_TIME


def test_from_index_mission_phase_is_derived_from_the_time() -> None:
    row = index_row(MISSION_PHASE_NAME='TOUR')
    [(_, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert ir.dict['MISSION_PHASE_NAME'] == 'HUYGENS DESCENT'


def test_from_file_mission_phase_is_derived_from_the_time(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, MISSION_PHASE_NAME='SCIENCE CRUISE')
    (_, ir) = CassiniVIMS.from_file(path, astrometry=True)
    assert ir.dict['MISSION_PHASE_NAME'] == 'HUYGENS DESCENT'
    assert ir.label_dict['MISSION_PHASE_NAME'] == 'SCIENCE CRUISE'


def test_label_from_index_row_leaves_row_unchanged() -> None:
    row = index_row()
    CassiniVIMS._label_from_index_row(row)
    assert row == index_row()


def test_from_index_image_matches_from_file(image_pair: Observations) -> None:
    [pair] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[index_row()])
    for (from_index, from_file) in zip(pair, image_pair, strict=True):
        assert type(from_index) is type(from_file)
        assert from_index.time == approx_time(from_file.time)
        assert tuple(from_index.fov.uv_shape.vals) == tuple(from_file.fov.uv_shape.vals)


def test_from_index_filepath_and_no_data() -> None:
    [(_, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[index_row()])
    assert ir.filepath == 'COVIMS_0001/data/2005001T000000/v0000000001_1.lbl'
    assert not hasattr(ir, 'data')


@pytest.mark.parametrize(('mode', 'steps'), [('POINT', 64), ('OCCULTATION', 4096)])
def test_from_index_point_assumes_full_buffer(mode: str, steps: int) -> None:
    row = index_row(INSTRUMENT_MODE_ID=mode, SWATH_WIDTH=1, SWATH_LENGTH=1,
                    VIS_POWER_STATE_FLAG='OFF')
    [(vis, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert vis is None
    assert type(ir) is oops.observation.Pixel
    assert ir.cadence.shape == (steps,)
    assert ir.time[0] == approx_time(julian.tdb_from_iso(START_TIME))


def test_from_index_point_with_vis_on() -> None:
    row = index_row(INSTRUMENT_MODE_ID='POINT', SWATH_WIDTH=1, SWATH_LENGTH=1)
    [(vis, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert type(vis) is oops.observation.Pixel
    assert vis.cadence.shape == (64,)
    assert vis.time[0] == approx_time(ir.time[0])


def test_from_index_point_with_ir_off() -> None:
    row = index_row(INSTRUMENT_MODE_ID='POINT', SWATH_WIDTH=1, SWATH_LENGTH=1,
                    IR_POWER_STATE_FLAG='OFF')
    [(vis, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert ir is None
    assert type(vis) is oops.observation.Pixel


def test_from_index_point_ignores_placeholder_exposure_of_off_channels() -> None:
    row = index_row(INSTRUMENT_MODE_ID='POINT', SWATH_WIDTH=1, SWATH_LENGTH=1,
                    IR_EXPOSURE=-999., VIS_POWER_STATE_FLAG='OFF')
    [pair] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert pair == (None, None)


def test_from_index_vis_off_tolerates_placeholder_exposure() -> None:
    row = index_row(VIS_POWER_STATE_FLAG='OFF', VIS_EXPOSURE=-999.)
    [(vis, ir)] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert vis is None
    assert type(ir) is oops.observation.TimedImage


@pytest.mark.parametrize(('changes', 'on_index'), [
    ({'VIS_EXPOSURE': -999.}, 1),
    ({'IR_EXPOSURE': 0.}, 0),
], ids=['VIS', 'IR'])
def test_from_index_treats_channel_without_exposure_as_off(changes: dict[str, Any],
                                                           on_index: int) -> None:
    [pair] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[index_row(**changes)])
    assert pair[1 - on_index] is None
    assert type(pair[on_index]) is oops.observation.TimedImage


def test_from_index_select() -> None:
    [ir] = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[index_row()], select='IR')
    assert ir.detector == 'IR'


def test_from_index_leaves_rows_unchanged() -> None:
    rows = [index_row()]
    CassiniVIMS.from_index('INDEX.LBL', row_dicts=rows)
    assert rows == [index_row()]


def test_fov_override(tmp_path: pathlib.Path) -> None:
    fov = oops.fov.FlatFOV((1.e-3, 1.e-3), (4, 2))
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path), fov=fov)
    assert [obs.fov for obs in pair] == [fov, fov]


@pytest.mark.parametrize(('target_name', 'target'), [('SATURN', 'SATURN'),
                                                     ('DARK SKY', 'NONE')])
def test_target_from_label(tmp_path: pathlib.Path, target_name: str, target: str) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path, TARGET_NAME=target_name))
    assert [obs.target for obs in pair] == [target, target]
    assert [obs.label_target for obs in pair] == [target_name, target_name]
    assert [obs.lightsource for obs in pair] == ['SUN', 'SUN']


def test_clock_counts_from_label(tmp_path: pathlib.Path) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(
        tmp_path, SPACECRAFT_CLOCK_START_COUNT='1/1483232491.160',
        SPACECRAFT_CLOCK_STOP_COUNT='1/1483232501.160'))
    assert [obs.spacecraft_clock_start_count for obs in pair] == ['1/1483232491.160'] * 2
    assert [obs.spacecraft_clock_stop_count for obs in pair] == ['1/1483232501.160'] * 2


def test_clock_counts_from_index_row() -> None:
    row = index_row(SPACECRAFT_CLOCK_START_COUNT='1/1483232491.160',
                    SPACECRAFT_CLOCK_STOP_COUNT='1/1483232501.160')
    (pair,) = CassiniVIMS.from_index('INDEX.LBL', row_dicts=[row])
    assert [obs.spacecraft_clock_start_count for obs in pair] == ['1/1483232491.160'] * 2
    assert [obs.spacecraft_clock_stop_count for obs in pair] == ['1/1483232501.160'] * 2


def test_no_clock_counts_without_items(tmp_path: pathlib.Path) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path))
    assert not hasattr(pair[0], 'spacecraft_clock_start_count')
    assert not hasattr(pair[0], 'spacecraft_clock_stop_count')


@pytest.mark.parametrize(('obs_id', 'star'), [
    ('VIMS_000SA_ALPBOOCC001_PRIME', 'alf Boo'),
    ('VIMS_000SA_URGAMCRUETACAL001_PRIME', 'gam Cru'),
], ids=['occultation', 'repaired'])
def test_star_lightsource_from_observation_id(tmp_path: pathlib.Path, obs_id: str,
                                              star: str) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path, OBSERVATION_ID=obs_id))
    source = oops.lightsource.star_lookup(star)
    assert [obs.lightsource for obs in pair] == [source, source]
    assert [obs.observation_id for obs in pair] == [obs_id, obs_id]


def test_unknown_star_in_observation_id(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, OBSERVATION_ID='VIMS_000SA_NOSUCHSTAROCC001_PRIME')
    pair = CassiniVIMS.from_file(path)
    assert [obs.lightsource for obs in pair] == ['SUN', 'SUN']


def test_star_repair_with_an_alternative_name(tmp_path: pathlib.Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(vims._OBS_CODE_REPAIRS, 'ALPBO', ('alf Boo', 'VIMS ALPBO'))
    path = write_pds3_cube(tmp_path, OBSERVATION_ID='VIMS_000SA_ALPBOOCC001_PRIME')
    (_, ir) = CassiniVIMS.from_file(path)
    assert 'VIMS ALPBO' in ir.lightsource.alt_names


def test_star_target_from_label(tmp_path: pathlib.Path) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path, TARGET_NAME='SPICA'))
    source = oops.lightsource.star_lookup('SPICA')
    assert [obs.target for obs in pair] == ['NONE', 'NONE']
    assert [obs.lightsource for obs in pair] == [source, source]


@pytest.mark.usefixtures('saturn_path')
def test_tracker_follows_label_target(tmp_path: pathlib.Path) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path), tracker='midtime')
    frames = [oops.Frame.as_primary_frame(obs.frame) for obs in pair]
    assert [type(frame) for frame in frames] == [oops.frame.TrackerFrame] * 2


def test_target_override(tmp_path: pathlib.Path) -> None:
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path), target='TITAN')
    assert [obs.target for obs in pair] == ['TITAN', 'TITAN']


def test_custom_frame(tmp_path: pathlib.Path, fake_spice: FakeSpice) -> None:
    frame = oops.frame.Cmatrix(oops.Matrix3.IDENTITY, oops.Frame.J2000,
                               frame_id='TEST_CMATRIX')
    pair = CassiniVIMS.from_file(write_pds3_cube(tmp_path), frame=frame)
    assert [obs.frame for obs in pair] == [frame.wayframe, frame.wayframe]
    assert not _Cassini.CK_LOADED.any()
    assert _Cassini.SPK_LOADED.any()
    assert fake_spice.spice_frames == []


def test_host_from_file_dispatches_to_vims(tmp_path: pathlib.Path) -> None:
    pair = oops.Host.from_file(write_pds3_cube(tmp_path), astrometry=True)
    assert [obs.instrument for obs in pair] == ['VIMS', 'VIMS']

##########################################################################################
# Index detection
##########################################################################################

_VIMS_INDEX_KEYWORDS = ['INSTRUMENT_HOST_ID = "CO"', 'INSTRUMENT_ID = "VIMS"']


def write_index(directory: pathlib.Path, keywords: list[str],
                volume_id: str) -> pathlib.Path:
    """Write a one-row, one-column index of VOLUME_ID; return its label's path."""

    row = f'"{volume_id:<11}"\r\n'
    (directory / 'index.tab').write_text(row, newline='')
    label = (['PDS_VERSION_ID = PDS3', 'RECORD_TYPE = FIXED_LENGTH',
              f'RECORD_BYTES = {len(row)}', 'FILE_RECORDS = 1',
              '^INDEX_TABLE = "index.tab"'] + keywords
             + ['OBJECT = INDEX_TABLE', '  INTERCHANGE_FORMAT = ASCII',
                f'  ROW_BYTES = {len(row)}', '  ROWS = 1', '  COLUMNS = 1',
                '  OBJECT = COLUMN', '    NAME = VOLUME_ID', '    DATA_TYPE = CHARACTER',
                '    START_BYTE = 2', '    BYTES = 11', '  END_OBJECT = COLUMN',
                'END_OBJECT = INDEX_TABLE', 'END', ''])
    path = directory / 'index.lbl'
    path.write_text('\r\n'.join(label), newline='')
    return path


@pytest.mark.parametrize(('keywords', 'expected'), [
    (_VIMS_INDEX_KEYWORDS, True),
    (['INSTRUMENT_HOST_ID = "CO"', 'INSTRUMENT_ID = "ISS"'], None),
    (['INSTRUMENT_HOST_ID = "GO"', 'INSTRUMENT_ID = "VIMS"'], None),
    ([], None),
], ids=['vims', 'other-instrument', 'other-host', 'unidentified'])
def test_detection_in_index(keywords: list[str], expected: bool | None) -> None:
    label = Pds3Label(['PDS_VERSION_ID = PDS3', *keywords, 'END'])
    assert CassiniVIMS._detect_in_index(label) is expected


@pytest.mark.parametrize(('row', 'expected'), [
    ({'VOLUME_ID': 'COVIMS_0040'}, True),
    ({'VOLUME_ID': 'COISS_2001'}, False),
    ({}, False),
], ids=['vims', 'other-volume', 'empty'])
def test_detection_in_row(row: dict[str, str], expected: bool) -> None:
    assert CassiniVIMS._detect_in_row(row) is expected


@pytest.mark.parametrize(('detector', 'label'), [
    ('_detect_in_pds3', {'INSTRUMENT_HOST_NAME': {'AAA', 'BBB'},
                         'INSTRUMENT_ID': 'VIMS'}),
    ('_detect_in_pds3', {'INSTRUMENT_HOST_NAME': 'CASSINI ORBITER',
                         'INSTRUMENT_ID': {'AAA', 'BBB'}}),
    ('_detect_in_pds3', {'QUBE': {'AAA', 'BBB'}}),
    ('_detect_in_row', {'VOLUME_ID': {'AAA', 'BBB'}}),
], ids=['pds3-host', 'pds3-instrument', 'pds3-qube', 'row-volume'])
def test_a_detector_declines_a_label_that_gives_a_set(detector: str,
                                                      label: dict[str, Any]) -> None:
    """Another mission's label may give a set where this host expects a string."""

    assert getattr(CassiniVIMS, detector)(label) is False


@pytest.mark.parametrize(('keywords', 'volume_id'), [
    (_VIMS_INDEX_KEYWORDS, 'COVIMS_0040'),
    ([], 'COVIMS_0040'),
], ids=['from-label', 'from-row'])
def test_index_rows_accepts_vims_index(tmp_path: pathlib.Path, keywords: list[str],
                                       volume_id: str) -> None:
    path = write_index(tmp_path, keywords, volume_id)
    rows = CassiniVIMS._index_rows(path, supplement=None)
    assert [row['VOLUME_ID'] for row in rows] == [volume_id]


def test_index_rows_rejects_other_index(tmp_path: pathlib.Path) -> None:
    path = write_index(tmp_path, [], 'COISS_2001')
    with pytest.raises(WrongHostError, match='not a Cassini VIMS index'):
        CassiniVIMS._index_rows(path, supplement=None)

##########################################################################################
# select
##########################################################################################


@pytest.mark.parametrize(('select', 'detectors'), [
    ('VIS', 'VIS'),
    ('ir', 'IR'),
    (0, 'VIS'),
    (-1, 'IR'),
    (slice(1, None), ['IR']),
    (('IR',), 'IR'),
    ((slice(1, None),), ['IR']),
], ids=['VIS', 'ir', 'index', 'negative', 'slice', 'tuple-name', 'tuple-slice'])
def test_select(tmp_path: pathlib.Path, select: Any, detectors: str | list[str]) -> None:
    result = CassiniVIMS.from_file(write_pds3_cube(tmp_path), select=select)
    if isinstance(result, tuple):
        assert [obs.detector for obs in result] == detectors
    else:
        assert result.detector == detectors


def test_host_from_file_passes_select(tmp_path: pathlib.Path) -> None:
    obs = oops.Host.from_file(write_pds3_cube(tmp_path), select='IR', astrometry=True)
    assert obs.detector == 'IR'


def test_select_inactive_channel(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, POWER_STATE_FLAG=['ON', 'OFF'])
    assert CassiniVIMS.from_file(path, select='VIS') is None


@pytest.mark.parametrize(('select', 'error', 'message'), [
    ('UV', ValueError, "unrecognized select name: 'UV'"),
    (2, IndexError, 'select index out of range: 2'),
    (('IR', 'VIS'), IndexError, "invalid select ('IR', 'VIS')"),
    (1.5, TypeError, 'invalid select: 1.5'),
], ids=['name', 'index', 'tuple', 'type'])
def test_select_errors(tmp_path: pathlib.Path, select: Any, error: type[Exception],
                       message: str) -> None:
    with pytest.raises(error, match=re.escape(message)):
        CassiniVIMS.from_file(write_pds3_cube(tmp_path), select=select)

##########################################################################################
# meshgrid_and_times()
##########################################################################################


def test_meshgrid_and_times(image_pair: Observations) -> None:
    (meshgrid, time) = CassiniVIMS.meshgrid_and_times(image_pair[1], oversample=2,
                                                      extend=0.)
    # A 4x2 FOV sampled twice per pixel, including both edges, in (v,u) order
    assert meshgrid.shape == (5, 9)
    assert time.shape == meshgrid.shape


def test_meshgrid_and_times_rejects_other_instruments(image_pair: Observations) -> None:
    obs = image_pair[1]
    obs.insert_subfield('instrument', 'ISS')
    with pytest.raises(WrongHostError, match='not a VIMS observation: ISS'):
        CassiniVIMS.meshgrid_and_times(obs)


def test_meshgrid_and_times_rejects_unknown_sampling(image_pair: Observations) -> None:
    obs = image_pair[0]
    obs.insert_subfield('sampling', 'UNDER')
    with pytest.raises(oops.OopsValueError,
                       match='no meshgrid for a VIMS VIS observation in UNDER sampling'):
        CassiniVIMS.meshgrid_and_times(obs)

##########################################################################################
# File subfields, metadata, timing and failures
##########################################################################################


def test_path_attributes(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path)
    (vis, _) = CassiniVIMS.from_file(path)
    cube = tmp_path / 'v0000000001_1.qub'
    assert vis.filepath == FCPath(cube)
    assert vis.image_abspath == cube.resolve()
    assert vis.label_abspath == path.resolve()
    assert not hasattr(vis, 'abspath')


def test_astrometry_has_no_image_abspath(tmp_path: pathlib.Path) -> None:
    (vis, _) = CassiniVIMS.from_file(write_pds3_cube(tmp_path), astrometry=True)
    assert not hasattr(vis, 'image_abspath')


def test_pointing_subfields(image_pair: Observations) -> None:
    assert [obs.ck_object_id for obs in image_pair] == [-82000, -82000]
    assert [obs.ck_sclk_id for obs in image_pair] == [-82, -82]
    assert [obs.spice_frame_is_frozen for obs in image_pair] == [False, False]


def test_vis_exposure_floor(tmp_path: pathlib.Path) -> None:
    (vis, _) = CassiniVIMS.from_file(write_pds3_cube(tmp_path,
                                                     EXPOSURE_DURATION=[100., 0.]))
    assert vis.cadence.texp == 1.e-8


def test_truncated_cube(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path)
    cube = tmp_path / 'v0000000001_1.qub'
    cube.write_bytes(cube.read_bytes()[:-1000])
    with pytest.raises(HostFormatError,
                       match=re.escape(f'{FCPath(cube)} ends before the cube that its '
                                       'label describes')):
        CassiniVIMS.from_file(path)


def test_label_without_a_needed_item(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path)
    path.write_text(path.read_text().replace(f'STOP_TIME = {STOP_TIME}', ''))
    with pytest.raises(HostFormatError,
                       match=re.escape(f"{path}: KeyError: 'STOP_TIME'")):
        CassiniVIMS.from_file(path, astrometry=True)


def test_rejects_another_hosts_label(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path, INSTRUMENT_ID='ISSNA')
    with pytest.raises(WrongHostError, match='not a Cassini VIMS PDS3 label'):
        CassiniVIMS.from_file(path)


def test_rejects_unknown_keywords(tmp_path: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'enclose'"):
        CassiniVIMS.from_file(write_pds3_cube(tmp_path), enclose=True)


# The options are checked when the method is called, before the missing file is read and
# before the host is initialized
@pytest.mark.parametrize('method', ['from_file', 'from_index'])
def test_invalid_pds3_options_before_any_file_is_read(tmp_path: pathlib.Path,
                                                      method: str) -> None:
    with pytest.raises(oops.OopsValueError, match='invalid pds3_options: other'):
        getattr(CassiniVIMS, method)(tmp_path / 'missing.lbl', pds3_options={'other': 1})
    assert not CassiniVIMS._initialized


def test_clock_seconds_read_the_fraction_as_a_decimal(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # The clock kernel reads the digits after the point as 1/256 s ticks
    def scs2e(code: int, count: str) -> float:
        (seconds, ticks) = count.split('.')
        return float(seconds) + int(ticks) / 256.

    monkeypatch.setattr(cspyce, 'scs2e', scs2e)
    assert CassiniVIMS._tdb_from_clock_seconds(1640775127.5) == 1640775127.5

##########################################################################################
# Label-text corrections
##########################################################################################


@pytest.mark.parametrize(('text', 'expected'), [
    ('GAIN_MODE_ID = (N/A, LOW)\n', 'GAIN_MODE_ID = ("N/A", LOW)\n'),
    ('GAIN_MODE_ID = (LOW, N/A)\n', 'GAIN_MODE_ID = (LOW, "N/A")\n'),
    ('FLAG = OFF/* IR high resolution,\n     IR low resolution */\nX = 1\n',
     'FLAG = OFF/* IR high resolution,      IR low resolution */\nX = 1\n'),
], ids=['n/a-first', 'n/a-last', 'two-line-comment'])
def test_correct_label_text(text: str, expected: str) -> None:
    assert CassiniVIMS._correct_label_text(text, FCPath('v.lbl')) == expected


def test_correct_label_text_leaves_a_good_label() -> None:
    text = 'DESCRIPTION = "N/A"\nFLAG = OFF /* one line */\nEND\n'
    assert CassiniVIMS._correct_label_text(text, FCPath('v.lbl')) == text


def test_corrects_a_label_that_strict_refuses(tmp_path: pathlib.Path) -> None:
    path = write_pds3_cube(tmp_path)
    path.write_bytes(path.read_bytes().replace(
        b'PACKING_FLAG = "OFF"',
        b'PACKING_FLAG = "OFF"/* first line\r\n    second line */\r\n'
        b'GAIN_MODE_ID = (N/A, LOW)'))
    (vis, _) = CassiniVIMS.from_file(path, astrometry=True)
    assert vis.label_dict['GAIN_MODE_ID'] == ['N/A', 'LOW']
    assert vis.dict['GAIN_MODE_ID'] == [None, 'LOW']

##########################################################################################
# from_index() with its tables
##########################################################################################


def write_vims_index(directory: pathlib.Path) -> pathlib.Path:
    """Write a two-row VIMS index and its supplement, in the other order; return the
    index label's path."""

    rows = [index_row(), index_row(FILE_NAME='v0000000002_1.qub', TARGET_NAME='TITAN')]
    names = [name for name in rows[0] if name != 'FILE_SPECIFICATION_NAME']
    columns: dict[str, list[Any]] = {name: [row[name] for row in rows] for name in names}
    columns['PATH_NAME'] = ['/data/2005001T000000'] * 2
    index = write_table(directory, 'COVIMS_0001_index', columns)
    write_table(directory, 'COVIMS_0001_supplemental_index',
                {'VOLUME_ID': ['COVIMS_0001'] * 2,
                 'FILE_SPECIFICATION_NAME': ['data/2005001T000000/v0000000002_1.lbl',
                                             'data/2005001T000000/v0000000001_1.lbl']})
    return index


def test_from_index_pairs_rows_by_file(tmp_path: pathlib.Path) -> None:
    pairs = list(CassiniVIMS.from_index(write_vims_index(tmp_path)))
    assert [ir.filepath for (_, ir) in pairs] == [
        'COVIMS_0001/data/2005001T000000/v0000000001_1.lbl',
        'COVIMS_0001/data/2005001T000000/v0000000002_1.lbl']
    assert [ir.target for (_, ir) in pairs] == ['SATURN', 'TITAN']


def test_from_index_dict_is_the_row(tmp_path: pathlib.Path) -> None:
    [(_, ir), _] = CassiniVIMS.from_index(write_vims_index(tmp_path))
    assert ir.dict['FILE_NAME'] == 'v0000000001_1.qub'
    assert 'FILE_NAME_mask' in ir.dict
    assert 'SPECTRAL_QUBE' not in ir.dict


def test_from_index_missing_supplement(tmp_path: pathlib.Path) -> None:
    path = write_vims_index(tmp_path)
    (tmp_path / 'COVIMS_0001_supplemental_index.lbl').unlink()
    with pytest.raises(FileNotFoundError):
        CassiniVIMS.from_index(path)

##########################################################################################
# Time backplanes and parsed content
##########################################################################################

_TIME_SUFFIXES = ['SLICE_TIME_SECONDS', 'SLICE_TIME_TICKS']


def time_backplanes(seconds: np.ndarray) -> np.ndarray:
    """Time backplanes of a cube with whole seconds, in (backplane, line, sample)
    order."""

    return np.stack([seconds, np.zeros_like(seconds)]).astype('int32')


def test_time_backplane_gives_the_start(tmp_path: pathlib.Path) -> None:
    seconds = 1000 + np.arange(8).reshape(2, 4)
    path = write_pds3_cube(tmp_path, suffix_names=_TIME_SUFFIXES,
                           backplanes=time_backplanes(seconds))
    (vis, ir) = CassiniVIMS.from_file(path)
    assert ir.time[0] == approx_time(1000.)
    assert vis.time[0] == approx_time(1000.)


def test_time_backplane_with_only_its_first_time(tmp_path: pathlib.Path) -> None:
    seconds = np.full((2, 4), -8192)
    seconds[0, 0] = 1000
    path = write_pds3_cube(tmp_path, suffix_names=_TIME_SUFFIXES,
                           backplanes=time_backplanes(seconds))
    (_, ir) = CassiniVIMS.from_file(path)
    assert ir.time[0] == approx_time(1000.)


def test_time_backplane_with_invalid_times(tmp_path: pathlib.Path) -> None:
    seconds = 1000 + np.arange(8).reshape(2, 4)
    seconds[1, 1] = -8192
    path = write_pds3_cube(tmp_path, suffix_names=_TIME_SUFFIXES,
                           backplanes=time_backplanes(seconds))
    with pytest.raises(HostFormatError, match='invalid embedded times in '):
        CassiniVIMS.from_file(path)


@pytest.mark.parametrize(('samples', 'lines', 'changes'), [
    (4, 2, {}),
    (4, 1, {'SWATH_LENGTH': 1}),
    (2, 1, {'SWATH_WIDTH': 1, 'SWATH_LENGTH': 1}),
], ids=['image', 'single-line', 'point'])
def test_overwritten_channel_times_each_pixel(
        tmp_path: pathlib.Path, samples: int, lines: int,
        changes: dict[str, Any]) -> None:
    # With OVERWRITTEN_CHANNEL_FLAG ON, the IR pixels follow the time backplane, so the
    # last pixel starts at its own time
    seconds = 1000 + np.arange(samples * lines).reshape(lines, samples)
    path = write_pds3_cube(tmp_path, samples=samples, lines=lines,
                           suffix_names=_TIME_SUFFIXES,
                           backplanes=time_backplanes(seconds),
                           OVERWRITTEN_CHANNEL_FLAG='ON', POWER_STATE_FLAG=['ON', 'OFF'],
                           **changes)
    (_, ir) = CassiniVIMS.from_file(path)
    assert ir.time[1] == approx_time(seconds.max() + 0.1 * vims._TIME_FACTOR)


@pytest.mark.parametrize(('order', 'power', 'message'), [
    ([1, 0, 2, 3, 4, 5, 6, 7], ['ON', 'OFF'], 'invalid embedded times in '),
    (list(range(8)), ['ON', 'ON'], 'OCCULTATION mode with VIS channel ON in '),
], ids=['times-out-of-order', 'vis-on'])
def test_overwritten_channel_refused(
        tmp_path: pathlib.Path, order: list[int], power: list[str], message: str) -> None:
    seconds = 1000 + np.array(order).reshape(2, 4)
    path = write_pds3_cube(tmp_path, suffix_names=_TIME_SUFFIXES,
                           backplanes=time_backplanes(seconds),
                           OVERWRITTEN_CHANNEL_FLAG='ON', POWER_STATE_FLAG=power)
    with pytest.raises(HostFormatError, match=message):
        CassiniVIMS.from_file(path)

##########################################################################################
# Archive files (see conftest.py for what was cut from each)
##########################################################################################

CUBE_LABEL = TEST_FILES / 'v1880282410_1_edited.lbl'
CUBE = TEST_FILES / 'v1880282410_1_edited.qub'
SEGMENT_LABEL = TEST_FILES / 'v1880282514_1_001_edited.lbl'
VIMS_INDEX = TEST_FILES / 'COVIMS_0093_index_edited.lbl'

# The labels of the rows of the cut-down index, in index order
VIMS_INDEX_FILES = ['v1877829861_1.lbl', 'v1878577784_1.lbl', 'v1880282359_1.lbl',
                    'v1880282514_1_001.lbl', 'v1880282514_1_002.lbl',
                    'v1880282514_1_003.lbl', 'v1880282410_1.lbl', 'v1880282514_1_004.lbl']

# The values of v1880282410_1 that its label, its cube and its index row give alike, for
# the (VIS, IR) channels
CUBE_VALUES = {
    'VIS': {'type': 'TimedImage', 'detector': 'VIS', 'sampling': 'NORMAL',
            'label_target': 'ENCELADUS', 'target': 'ENCELADUS', 'lightsource': 'SUN',
            'observation_id': 'VIMS_286EN_SPOLE001', 'spice_frame_name': 'CASSINI_VIMS_V',
            'spice_frame_id': -82370, 'uv_shape': (10, 4)},
    'IR': {'type': 'TimedImage', 'detector': 'IR', 'sampling': 'NORMAL',
           'label_target': 'ENCELADUS', 'target': 'ENCELADUS', 'lightsource': 'SUN',
           'observation_id': 'VIMS_286EN_SPOLE001', 'spice_frame_name': 'CASSINI_VIMS_IR',
           'spice_frame_id': -82371, 'uv_shape': (10, 4)},
}

# The START_TIME and STOP_TIME of v1880282410_1 as each source writes them
CUBE_TIMES = {
    'lbl'  : {'START_TIME': '2017-213T11:30:47.891',
              'STOP_TIME': '2017-213T11:31:36.413'},
    'qub'  : {'START_TIME': '2017-213T11:30:47.891Z',
              'STOP_TIME': '2017-213T11:31:36.413Z'},
    'index': {'START_TIME': '2017-08-01T11:30:47.891',
              'STOP_TIME': '2017-08-01T11:31:36.413'},
}


# The clock readings of the exposure of each channel of v1880282410_1, which the test
# clock reads as seconds TDB
CUBE_EXPOSURE_SCLK = {
    'exposure_start_sclk'  : '1/554859117.074',
    'exposure_midtime_sclk': '1/554859141.327',
    'exposure_end_sclk'    : '1/554859165.580',
}


def vims_index_row(name: str) -> Observations:
    """The (VIS, IR) observations of the row of the cut-down COVIMS_0093 index for the
    named label."""

    row: Observations = next(pair for pair in CassiniVIMS.from_index(VIMS_INDEX)
                             if pair[1].basename == name)
    return row


def cube_source(source: str) -> Observations:
    """The (VIS, IR) observations of v1880282410_1 from its label ('lbl'), its cube
    ('qub') or its index row ('index')."""

    if source == 'index':
        return vims_index_row('v1880282410_1.lbl')
    pair: Observations = CassiniVIMS.from_file(CUBE.with_suffix('.' + source))
    return pair


def channel_values(obs: Any) -> dict[str, Any]:
    """The values of one channel of v1880282410_1 that every source gives alike."""

    names = ('detector', 'sampling', 'label_target', 'target', 'lightsource',
             'observation_id', 'spice_frame_name', 'spice_frame_id')
    values = {name: getattr(obs, name) for name in names}
    values['type'] = type(obs).__name__
    values['uv_shape'] = tuple(obs.fov.uv_shape.vals)
    for key in ('START_TIME', 'STOP_TIME'):
        values[key] = obs.dict[key]
    return values


@pytest.mark.parametrize('source', ['lbl', 'qub', 'index'])
def test_archive_vims_values(source: str) -> None:
    """The label, the cube and the index row of v1880282410_1 give the same values, and
    each its own text of the times."""

    (vis, ir) = cube_source(source)
    expected = {channel: values | CUBE_TIMES[source]
                for (channel, values) in CUBE_VALUES.items()}
    assert {'VIS': channel_values(vis), 'IR': channel_values(ir)} == expected


@pytest.mark.parametrize('source', ['lbl', 'qub', 'index'])
def test_archive_vims_times(source: str) -> None:
    """The four lines start at START_TIME; the last ends 16 ms before STOP_TIME."""

    (vis, ir) = cube_source(source)
    tstart = julian.tdb_from_iso('2017-08-01T11:30:47.891')
    tstop = julian.tdb_from_iso('2017-08-01T11:31:36.413')
    assert ir.time[0] == approx_time(tstart)
    assert ir.time[1] == pytest.approx(tstop, rel=0., abs=0.02)
    assert vis.time == ir.time


@pytest.mark.parametrize('source', ['lbl', 'qub', 'index'])
@pytest.mark.parametrize('channel', [0, 1], ids=['vis', 'ir'])
def test_archive_vims_exposure_sclk(source: str, channel: int) -> None:
    """The label, the cube and the index row of v1880282410_1 give the clock at the
    start, middle and end of the exposure of each channel."""

    assert exposure_sclk(cube_source(source)[channel]) == CUBE_EXPOSURE_SCLK


@pytest.mark.parametrize('absent', list(CUBE_EXPOSURE_SCLK))
def test_archive_vims_exposure_sclk_outside_the_clock_kernel(
        monkeypatch: pytest.MonkeyPatch, absent: str) -> None:
    """A time that the clock kernel does not cover leaves out its subfield alone."""

    refuse_sclk(monkeypatch, CUBE_EXPOSURE_SCLK[absent])
    expected = {name: count for (name, count) in CUBE_EXPOSURE_SCLK.items()
                if name != absent}
    (_, ir) = CassiniVIMS.from_file(CUBE_LABEL)
    assert exposure_sclk(ir) == expected


def test_archive_vims_exposure_sclk_follows_a_time_shift() -> None:
    """A time shift of 5 s moves each reading 5 s later."""

    (_, ir) = CassiniVIMS.from_file(CUBE_LABEL, timeshift=(5., 'T'))
    assert exposure_sclk(ir) == {
        'exposure_start_sclk'  : '1/554859122.074',
        'exposure_midtime_sclk': '1/554859146.327',
        'exposure_end_sclk'    : '1/554859170.580',
    }


def test_archive_vims_label_and_cube_give_one_array() -> None:
    """The label and the cube give the same arrays."""

    (label_vis, label_ir) = CassiniVIMS.from_file(CUBE_LABEL)
    (cube_vis, cube_ir) = CassiniVIMS.from_file(CUBE)
    assert np.array_equal(label_vis.data, cube_vis.data)
    assert np.array_equal(label_ir.data, cube_ir.data)


def test_archive_vims_arrays() -> None:
    """The VIS array has the first 96 bands, the IR array the other 256."""

    (vis, ir) = CassiniVIMS.from_file(CUBE_LABEL)
    assert vis.data.shape == (4, 10, 96)
    assert ir.data.shape == (4, 10, 256)
    assert vis.data[0, 0, 0] == 128
    assert ir.data[0, 0, 0] == -2


def test_archive_vims_label_paths() -> None:
    """Given the label, the file subfields name the cube and the label."""

    (_, ir) = CassiniVIMS.from_file(CUBE_LABEL)
    assert ir.filepath == FCPath(CUBE)
    assert ir.basename == 'v1880282410_1_edited.qub'
    assert ir.image_url == FCPath(CUBE).absolute().as_posix()
    assert ir.image_abspath == CUBE.resolve()
    assert ir.label_url == FCPath(CUBE_LABEL).absolute().as_posix()
    assert ir.label_abspath == CUBE_LABEL.resolve()


def test_archive_vims_cube_alone() -> None:
    """Given the cube, its attached label is `header_dict`, and no label is named."""

    (_, ir) = CassiniVIMS.from_file(CUBE)
    assert ir.header_dict['QUBE']['SWATH_WIDTH'] == 10
    assert 'label_url' not in ir.subfields


@pytest.mark.parametrize('source', ['file', 'index'])
def test_archive_vims_segment(source: str) -> None:
    """The label of a segment of an unpacked cube, read for astrometry, and its index row
    give an IR observation from START_TIME, with the VIS channel off."""

    if source == 'index':
        (vis, ir) = vims_index_row('v1880282514_1_001.lbl')
    else:
        (vis, ir) = CassiniVIMS.from_file(SEGMENT_LABEL, astrometry=True)
    assert vis is None
    assert ir.time[0] == approx_time(julian.tdb_from_iso('2017-08-01T11:29:57.687'))


def test_archive_vims_segment_label_corrections() -> None:
    """The segment's label, which the strict parser reads only once corrected, gives
    GAIN_MODE_ID = (LOW, N/A) and the PACKING_FLAG before its two-line comment."""

    (_, ir) = CassiniVIMS.from_file(SEGMENT_LABEL, astrometry=True)
    assert ir.dict['GAIN_MODE_ID'] == ['LOW', None]
    assert ir.dict['PACKING_FLAG'] == 'OFF'


def test_archive_vims_index_pairs_rows_by_cube() -> None:
    """Each index row, in index order, gets the supplement row of its own cube, which
    lists them in another order: the index's FILE_NAME and the supplement's
    FILE_SPECIFICATION_NAME, which gives `basename`, name the same cube."""

    rows = [ir for (_, ir) in CassiniVIMS.from_index(VIMS_INDEX)]
    assert [obs.dict['FILE_NAME'] for obs in rows] == [
        name.replace('.lbl', '.qub') for name in VIMS_INDEX_FILES]
    assert [obs.basename for obs in rows] == VIMS_INDEX_FILES


def test_archive_vims_index_occultation() -> None:
    """The occultation row of the sky gives an IR Pixel of the ring plane, lit by the
    star of its OBSERVATION_ID, VIMS_282RI_ALPCMACAL001_PRIME."""

    (vis, ir) = vims_index_row('v1877829861_1.lbl')
    assert vis is None
    assert isinstance(ir, oops.observation.Pixel)
    assert ir.target == 'SATURN_RING_PLANE'
    assert ir.lightsource.name == 'alf CMa'


def test_archive_vims_index_line() -> None:
    """The line row gives a VIS Slit1D and an IR RasterSlit1D of 64 pixels."""

    (vis, ir) = vims_index_row('v1878577784_1.lbl')
    assert isinstance(vis, oops.observation.Slit1D)
    assert isinstance(ir, oops.observation.RasterSlit1D)
    assert tuple(ir.fov.uv_shape.vals) == (64, 1)


def test_archive_vims_host_from_file() -> None:
    """oops.Host.from_file reads the cube's label with the VIMS host."""

    (_, ir) = oops.Host.from_file(CUBE_LABEL)
    assert ir.basename == 'v1880282410_1_edited.qub'


def test_archive_vims_host_from_index() -> None:
    """oops.Host.from_index reads the cut-down index with the VIMS host."""

    rows = oops.Host.from_index(VIMS_INDEX)
    assert [ir.basename for (_, ir) in rows] == VIMS_INDEX_FILES

##########################################################################################
