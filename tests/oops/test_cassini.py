##########################################################################################
# tests/oops/test_cassini.py
##########################################################################################
"""Tests for the mission-level support in host_cassini.oops._cassini."""

import datetime
import pathlib
import re
from typing import Any

import cspyce
import julian
import numpy as np
import pytest
import spicedb
from conftest import (FakeKernel, FakeSpice, FakeSpiceDB, kernel_for_months,
                      tdb_in_month)
from oops import OopsValueError
from oops.body import Body
from oops.host import HostFormatError, VicarHostError, WrongHostError
from vicar import VicarError

from host_cassini.oops._cassini import (_Cassini, _cassini_obs_id_code, _cruise_kernels,
                                        _file_errors, _fix_cassini_ring_target, _is_null,
                                        _iso_row_times, _iso_times, _metadata_subfields,
                                        _pds3_options_with_defaults, _sclk_from_tdb,
                                        _tdb_from_sclk, _without_nulls)

##########################################################################################
# Mission constants
##########################################################################################


def test_mission_spans_240_equal_months() -> None:
    span = _Cassini.DTDB * _Cassini.MONTHS
    assert span == pytest.approx(_Cassini.TDB1 - _Cassini.TDB0)


def test_mission_start_matches_start_time() -> None:
    start = _Cassini.TDB0
    assert start == pytest.approx(julian.tdb_from_iso('1997-10-01'))


def test_tour_falls_at_end_of_2002() -> None:
    assert julian.iso_from_tai(julian.tai_from_tdb(_Cassini.TOUR))[:10] == '2002-12-31'

##########################################################################################
# initialize_kernels()
##########################################################################################


def _lists() -> np.ndarray:
    return np.empty(_Cassini.MONTHS, dtype='object')


def _months_holding(lists: np.ndarray, kernel: FakeKernel) -> list[int]:
    return [m for m in range(_Cassini.MONTHS) if kernel in lists[m]]


def test_initialize_kernels_with_no_kernels_gives_empty_lists() -> None:
    lists = _lists()
    _Cassini.initialize_kernels([], lists)
    assert all(entry == [] for entry in lists)


@pytest.mark.parametrize(('start', 'stop', 'expected'), [
    (10.25, 10.5, [10]),
    (10.25, 12.5, [10, 11, 12]),
    (10.0 + 1000. / _Cassini.DTDB, 10.5, [9, 10]),
    (10.5, 11.0 - 1000. / _Cassini.DTDB, [10, 11]),
    (-5.0, 1.5, [0, 1]),
    (238.5, 250.0, [238, 239]),
], ids=['within-month', 'spans-months', 'slop-reaches-back', 'slop-reaches-forward',
        'starts-before-mission', 'ends-after-mission'])
def test_initialize_kernels_assigns_months(start: float, stop: float,
                                           expected: list[int]) -> None:
    # A kernel is listed from the month its start (less SLOP) falls in through the month
    # its stop (plus SLOP) falls in, clipped to the mission.
    kernel = kernel_for_months('k.bc', start, stop)
    lists = _lists()
    _Cassini.initialize_kernels([kernel], lists)
    assert _months_holding(lists, kernel) == expected


def test_initialize_kernels_keeps_kernel_order_within_a_month() -> None:
    first = kernel_for_months('first.bc', 10.1, 10.2)
    second = kernel_for_months('second.bc', 10.3, 10.4)
    lists = _lists()
    _Cassini.initialize_kernels([first, second], lists)
    assert lists[10] == [first, second]


def test_initialize_kernels_replaces_existing_entries() -> None:
    lists = _lists()
    lists[50] = [FakeKernel('stale.bc')]
    _Cassini.initialize_kernels([], lists)
    assert lists[50] == []

##########################################################################################
# load_kernels()
##########################################################################################


def _month_lists(contents: dict[int, list[FakeKernel]]) -> np.ndarray:
    lists = _lists()
    for m in range(_Cassini.MONTHS):
        lists[m] = contents.get(m, [])
    return lists


def _load(t0: float, t1: float, loaded: np.ndarray, lists: np.ndarray,
          kernel_dict: dict[str, Any]) -> None:
    # load_kernels, given every kernel of the monthly lists in the order of the months
    kernels: list[FakeKernel] = []
    for entry in lists:
        kernels += [kernel for kernel in entry if kernel not in kernels]
    _Cassini.load_kernels(t0, t1, loaded, kernels, lists, kernel_dict)


def test_load_kernels_loads_only_the_month() -> None:
    lists = _month_lists({9: [FakeKernel('a.bc')], 10: [FakeKernel('b.bc')],
                          11: [FakeKernel('c.bc')]})
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    _load(tdb_in_month(10.5), tdb_in_month(10.5), loaded, lists, {})
    assert list(np.nonzero(loaded)[0]) == [10]


def test_load_kernels_furnishes_only_the_month(fake_spicedb: FakeSpiceDB) -> None:
    lists = _month_lists({9: [FakeKernel('a.bc')], 10: [FakeKernel('b.bc')],
                          11: [FakeKernel('c.bc')]})
    _load(tdb_in_month(10.5), tdb_in_month(10.5),
          np.zeros(_Cassini.MONTHS, dtype='bool'), lists, {})
    assert fake_spicedb.furnished() == ['b.bc']


def test_load_kernels_furnishes_each_kernel_once(fake_spicedb: FakeSpiceDB) -> None:
    shared = FakeKernel('shared.bc')
    lists = _month_lists({10: [shared, FakeKernel('a.bc')], 11: [shared]})
    _load(tdb_in_month(10.5), tdb_in_month(11.5),
          np.zeros(_Cassini.MONTHS, dtype='bool'), lists, {})
    assert fake_spicedb.furnished() == ['shared.bc', 'a.bc']


def test_load_kernels_records_furnished_kernels() -> None:
    kernel = FakeKernel('a.bc')
    kernel_dict: dict[str, Any] = {}
    _load(tdb_in_month(10.5), tdb_in_month(10.5),
          np.zeros(_Cassini.MONTHS, dtype='bool'),
          _month_lists({10: [kernel]}), kernel_dict)
    assert kernel_dict == {'a.bc': kernel}


def test_load_kernels_records_no_kernel_that_failed_to_furnish(
        monkeypatch: pytest.MonkeyPatch) -> None:
    def furnish_kernels(*args: Any, **kwargs: Any) -> None:
        raise OSError('no such file')

    monkeypatch.setattr(spicedb, 'furnish_kernels', furnish_kernels)
    kernel_dict: dict[str, Any] = {}
    with pytest.raises(OSError, match='no such file'):
        _load(tdb_in_month(10.5), tdb_in_month(10.5),
              np.zeros(_Cassini.MONTHS, dtype='bool'),
              _month_lists({10: [FakeKernel('a.bc')]}), kernel_dict)
    assert kernel_dict == {}


def test_load_kernels_skips_kernels_already_furnished(fake_spicedb: FakeSpiceDB) -> None:
    kernel = FakeKernel('a.bc')
    _load(tdb_in_month(10.5), tdb_in_month(10.5),
          np.zeros(_Cassini.MONTHS, dtype='bool'),
          _month_lists({10: [kernel]}), {'a.bc': kernel})
    assert fake_spicedb.furnished() == []


def test_load_kernels_skips_months_already_loaded(fake_spicedb: FakeSpiceDB) -> None:
    lists = _month_lists({10: [FakeKernel('a.bc')], 11: [FakeKernel('b.bc')]})
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    loaded[10] = True
    _load(tdb_in_month(10.5), tdb_in_month(11.5), loaded, lists, {})
    assert fake_spicedb.furnished() == ['b.bc']


def test_load_kernels_marks_a_month_with_no_kernels_loaded() -> None:
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    _load(tdb_in_month(10.5), tdb_in_month(10.5), loaded,
          _month_lists({}), {})
    assert loaded[10]


def test_load_kernels_does_not_repeat_a_loaded_month(fake_spicedb: FakeSpiceDB) -> None:
    lists = _month_lists({10: [FakeKernel('a.bc')]})
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    kernel_dict: dict[str, Any] = {}
    _load(tdb_in_month(10.5), tdb_in_month(10.5), loaded, lists,
          kernel_dict)
    kernel_dict.clear()
    _load(tdb_in_month(10.5), tdb_in_month(10.5), loaded, lists,
          kernel_dict)
    assert fake_spicedb.furnished() == ['a.bc']


def test_load_kernels_covers_a_time_range() -> None:
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    _load(tdb_in_month(10.5), tdb_in_month(13.5), loaded,
          _month_lists({}), {})
    assert list(np.nonzero(loaded)[0]) == [10, 11, 12, 13]


@pytest.mark.parametrize('month', [-10.0, 250.0], ids=['before-mission', 'after-mission'])
def test_load_kernels_ignores_times_outside_mission(month: float) -> None:
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    _load(tdb_in_month(month), tdb_in_month(month), loaded,
          _month_lists({}), {})
    assert not loaded.any()


def test_load_kernels_clips_to_last_month() -> None:
    loaded = np.zeros(_Cassini.MONTHS, dtype='bool')
    _load(tdb_in_month(239.5), tdb_in_month(239.5), loaded,
          _month_lists({}), {})
    assert list(np.nonzero(loaded)[0]) == [239]


@pytest.mark.parametrize(('method', 'args', 'kind'), [
    ('load_ck', (tdb_in_month(20.5),), 'CK'),
    ('load_cks', (tdb_in_month(20.5), tdb_in_month(20.5)), 'CK'),
    ('load_spk', (tdb_in_month(20.5),), 'SPK'),
    ('load_spks', (tdb_in_month(20.5), tdb_in_month(20.5)), 'SPK'),
])
def test_load_methods_use_their_own_kernel_tables(method: str, args: tuple[float, ...],
                                                  kind: str) -> None:
    other = 'SPK' if kind == 'CK' else 'CK'
    kernels = [kernel_for_months('k', 20.1, 20.2)]
    setattr(_Cassini, kind + '_KERNELS', kernels)
    _Cassini.initialize_kernels(kernels, getattr(_Cassini, kind + '_LIST'))
    getattr(_Cassini, method)(*args)
    assert list(getattr(_Cassini, kind + '_DICT')) == ['k']
    assert not getattr(_Cassini, other + '_LOADED').any()

##########################################################################################
# initialize()
##########################################################################################


def test_initialize_defines_the_solar_system(fake_spice: FakeSpice) -> None:
    _Cassini.initialize(planets=[6], asof='2020-01-01', mst_pck=False, irregulars=False)
    assert fake_spice.solar_system == [(('1997-10-01', '2017-10-01'),
                                        {'asof': '2020-01-01', 'planets': [6],
                                         'mst_pck': False, 'irregulars': False})]


@pytest.mark.parametrize(('planets', 'passed'), [
    ([5, 7], [5, 7, 6]), (5, [5, 6]), ([5, 6], [5, 6]), (None, None), (0, 0),
    ([], [6]), (np.int64(5), [5, 6]),
], ids=['list-without-saturn', 'one-planet', 'list-with-saturn', 'none', 'zero',
        'empty-list', 'numpy-integer'])
def test_initialize_always_defines_saturn(fake_spice: FakeSpice, planets: Any,
                                          passed: Any) -> None:
    _Cassini.initialize(planets=planets)
    assert fake_spice.solar_system[0][1]['planets'] == passed


def test_initialize_leaves_the_callers_planets_unchanged() -> None:
    planets = [5, 7]
    _Cassini.initialize(planets=planets)
    assert planets == [5, 7]


def test_initialize_loads_leap_seconds(fake_spice: FakeSpice) -> None:
    _Cassini.initialize()
    assert fake_spice.leap_seconds == 1


def test_initialize_defines_the_cassini_path(fake_spice: FakeSpice) -> None:
    _Cassini.initialize()
    assert fake_spice.spice_paths == [('CASSINI', 'SATURN')]


@pytest.mark.parametrize(('kind', 'select', 'option', 'sets'), [
    ('spk', 'select_spk', 'reconstructed', ['CAS-SPK-RECONSTRUCTED']),
    ('spk', 'select_spk', 'Predicted', ['CAS-SPK-PREDICTED']),
    ('ck', 'select_ck', 'reconstructed', ['CAS-CK-RECONSTRUCTED', 'CAS-CK-JUP']),
    ('ck', 'select_ck', 'Predicted', ['CAS-CK-PREDICTED']),
], ids=['spk-reconstructed', 'spk-predicted', 'ck-reconstructed', 'ck-predicted'])
def test_initialize_selects_kernel_sets(fake_spicedb: FakeSpiceDB, kind: str, select: str,
                                        option: str, sets: list[str]) -> None:
    _Cassini.initialize(asof='2020-01-01', **{kind: option})
    assert fake_spicedb.named(select) == [
        ((-82,), {'name': name, 'time': ('1997-10-01', '2017-10-01'),
                  'asof': '2020-01-01'})
        for name in sets]


def test_initialize_distributes_selected_kernels(fake_spicedb: FakeSpiceDB) -> None:
    spk = kernel_for_months('s.bsp', 30.2, 30.4)
    ck = kernel_for_months('c.bc', 200.2, 200.4)
    jup_ck = kernel_for_months('jup.bc', 37.2, 37.4)
    fake_spicedb.spk_kernels = [spk]
    fake_spicedb.ck_kernels = {'CAS-CK-RECONSTRUCTED': [ck], 'CAS-CK-JUP': [jup_ck]}
    _Cassini.initialize()
    assert _Cassini.SPK_LIST[30] == [spk]
    assert _Cassini.CK_LIST[200] == [ck]
    assert _Cassini.CK_LIST[37][-1] is jup_ck


@pytest.mark.parametrize(('kind', 'select'), [('spk', 'select_spk'), ('ck', 'select_ck')])
def test_initialize_none_skips_kernel_selection(fake_spicedb: FakeSpiceDB, kind: str,
                                                select: str) -> None:
    _Cassini.initialize(**{kind: 'none'})
    assert fake_spicedb.named(select) == []


@pytest.mark.parametrize('kind', ['SPK', 'CK'])
def test_initialize_none_marks_every_month_loaded(kind: str) -> None:
    _Cassini.initialize(**{kind.lower(): 'NONE'})
    assert getattr(_Cassini, kind + '_LOADED').all()
    assert all(entry == [] for entry in getattr(_Cassini, kind + '_LIST'))


@pytest.mark.parametrize(('ck', 'gapfill', 'expected'), [
    ('reconstructed', True, [((-82,), {'name': 'CAS-CK-GAPFILL', 'asof': None})]),
    ('reconstructed', False, []),
    ('predicted', True, []),
    ('none', True, []),
])
def test_initialize_gapfill(fake_spicedb: FakeSpiceDB, ck: str, gapfill: bool,
                            expected: list[Any]) -> None:
    _Cassini.initialize(ck=ck, gapfill=gapfill)
    assert fake_spicedb.named('furnish_ck') == expected


def test_initialize_chooses_gapfill_cks_by_date(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.initialize(asof='2010-01-01')
    assert fake_spicedb.named('furnish_ck') == [
        ((-82,), {'name': 'CAS-CK-GAPFILL', 'asof': '2010-01-01'})]


def test_initialize_loads_every_gapfill_ck_when_none_has_a_date(
        fake_spicedb: FakeSpiceDB) -> None:
    # The SPICE database gives the gapfill kernels no release date, which no date selects
    fake_spicedb.undated = {'CAS-CK-GAPFILL'}
    _Cassini.initialize(asof='2010-01-01')
    assert fake_spicedb.named('furnish_ck')[-1] == ((-82,), {'name': 'CAS-CK-GAPFILL'})


def test_initialize_opens_and_closes_the_database(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.initialize()
    names = fake_spicedb.call_names()
    assert names[0] == 'open_db'
    assert names[-1] == 'close_db'


def test_initialize_sets_initialized() -> None:
    _Cassini.initialize()
    assert _Cassini.initialized


def test_initialize_ignores_later_calls(fake_spicedb: FakeSpiceDB,
                                        fake_spice: FakeSpice) -> None:
    _Cassini.initialize()
    count = len(fake_spicedb.calls)
    _Cassini.initialize(spk='predicted')
    assert len(fake_spicedb.calls) == count
    assert fake_spice.leap_seconds == 1

##########################################################################################
# reset()
##########################################################################################


def test_reset_restores_initial_state() -> None:
    _Cassini.initialize(spk='none', ck='none')
    _Cassini.load_instruments()
    _Cassini.CK_DICT['x'] = FakeKernel('x')
    _Cassini.reset()
    assert not _Cassini.initialized
    assert _Cassini.loaded_instruments == []
    assert not _Cassini.CK_LOADED.any()
    assert not _Cassini.SPK_LOADED.any()
    assert _Cassini.CK_DICT == {}

##########################################################################################
# load_instruments()
##########################################################################################


def _furnished_instruments(fake_spicedb: FakeSpiceDB) -> list[list[str]]:
    return [kwargs['inst'] for (_, kwargs) in fake_spicedb.named('furnish_inst')]


def test_load_instruments_loads_defaults_first(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments()
    assert _furnished_instruments(fake_spicedb) == [['ISS', 'VIMS', 'CIRS', 'UVIS']]


def test_load_instruments_uses_cassini_id(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments()
    assert fake_spicedb.named('furnish_inst')[0][0] == (-82,)


def test_load_instruments_adds_requested_to_defaults(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments(['RSS'])
    assert _furnished_instruments(fake_spicedb) == [['RSS', 'ISS', 'VIMS', 'CIRS',
                                                     'UVIS']]


def test_load_instruments_records_loaded_instruments() -> None:
    _Cassini.load_instruments(['RSS'])
    assert _Cassini.loaded_instruments == ['RSS', 'ISS', 'VIMS', 'CIRS', 'UVIS']


def test_load_instruments_second_call_does_nothing(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments()
    count = len(fake_spicedb.calls)
    _Cassini.load_instruments()
    assert len(fake_spicedb.calls) == count


def test_load_instruments_loads_only_new_instruments(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments()
    _Cassini.load_instruments(['ISS', 'RSS', 'RSS'])
    assert _furnished_instruments(fake_spicedb)[-1] == ['RSS']


def test_load_instruments_leaves_caller_list_unchanged() -> None:
    instruments = ['RSS']
    _Cassini.load_instruments(instruments)
    assert instruments == ['RSS']


def test_load_instruments_normalizes_asof(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments(asof='2010-02-03')
    assert fake_spicedb.named('furnish_inst')[0][1]['asof'] == '2010-02-03T00:00:00'


def test_load_instruments_closes_the_database(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.load_instruments()
    assert fake_spicedb.call_names() == ['open_db', 'furnish_inst', 'close_db']

##########################################################################################
# spice_instrument_kernel() and spice_frames_kernel()
##########################################################################################


def test_spice_instrument_kernel_returns_dict_and_name(fake_spicedb: FakeSpiceDB) -> None:
    assert _Cassini.spice_instrument_kernel('ISS') == (fake_spicedb.kernel_dict,
                                                       'cas_iss_v10.ti')


def test_spice_instrument_kernel_selects_ik(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.spice_instrument_kernel('ISS', asof='2010-02-03')
    assert fake_spicedb.named('select_inst') == [
        ((-82,), {'types': 'IK', 'inst': 'ISS', 'asof': '2010-02-03T00:00:00'})]


@pytest.mark.parametrize('method', ['spice_instrument_kernel', 'spice_frames_kernel'])
def test_text_kernels_are_furnished_fast(fake_spicedb: FakeSpiceDB, method: str) -> None:
    args = ('ISS',) if method == 'spice_instrument_kernel' else ()
    getattr(_Cassini, method)(*args)
    assert fake_spicedb.named('furnish_kernels') == [((fake_spicedb.inst_kernels,),
                                                      {'fast': True})]


def test_spice_frames_kernel_returns_dict_and_names(fake_spicedb: FakeSpiceDB) -> None:
    fake_spicedb.inst_kernels = [FakeKernel('cas_v42.tf'), FakeKernel('cas_v43.tf')]
    assert _Cassini.spice_frames_kernel() == (fake_spicedb.kernel_dict,
                                              ['cas_v42.tf', 'cas_v43.tf'])


def test_spice_frames_kernel_selects_fk(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.spice_frames_kernel(asof='2010-02-03')
    assert fake_spicedb.named('select_inst') == [
        ((-82,), {'types': 'FK', 'asof': '2010-02-03T00:00:00'})]

##########################################################################################
# used_kernels()
##########################################################################################


_JUPITER_TIME = (_Cassini.TOUR - 100., _Cassini.TOUR - 99.)
_SATURN_TIME = (_Cassini.TOUR, _Cassini.TOUR + 1.)
_PLANETS = [1, 199, 2, 299, 3, 399, 4, 499, 5, 599, 6, 699, 7, 799, 8, 899]


@pytest.fixture
def moons(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Body, 'JUPITER_MOONS_LOADED', [501, 502])
    monkeypatch.setattr(Body, 'SATURN_MOONS_LOADED', [601, 602])


@pytest.mark.usefixtures('moons')
@pytest.mark.parametrize(('time', 'all_planets', 'bodies'), [
    (_JUPITER_TIME, False, [5, 599, 501, 502]),
    (_SATURN_TIME, False, [6, 699, 601, 602]),
    (_JUPITER_TIME, True, [*_PLANETS, 501, 502]),
    (_SATURN_TIME, True, [*_PLANETS, 601, 602]),
], ids=['jupiter', 'saturn', 'jupiter-all-planets', 'saturn-all-planets'])
def test_used_kernels_bodies(fake_spicedb: FakeSpiceDB, time: tuple[float, float],
                             all_planets: bool, bodies: list[int]) -> None:
    _Cassini.used_kernels(time, 'iss', return_all_planets=all_planets)
    assert fake_spicedb.named('used_basenames')[0][1]['bodies'] == bodies


@pytest.mark.usefixtures('moons')
def test_used_kernels_query(fake_spicedb: FakeSpiceDB) -> None:
    assert _Cassini.used_kernels(_SATURN_TIME, 'iss') == fake_spicedb.used
    assert fake_spicedb.named('used_basenames') == [
        ((), {'types': None, 'time': _SATURN_TIME, 'inst': 'iss', 'sc': -82,
              'bodies': [6, 699, 601, 602]})]


def test_used_kernels_can_exclude_cks(fake_spicedb: FakeSpiceDB) -> None:
    _Cassini.used_kernels(_SATURN_TIME, 'iss', ck=False)
    types = fake_spicedb.named('used_basenames')[0][1]['types']
    assert types == [t for t in spicedb.KERNEL_TYPE_SORT_ORDER if t != 'CK']


@pytest.mark.usefixtures('moons')
@pytest.mark.parametrize('all_planets', [False, True])
def test_used_kernels_leaves_moon_lists_unchanged(all_planets: bool) -> None:
    _Cassini.used_kernels(_SATURN_TIME, 'iss', return_all_planets=all_planets)
    assert Body.SATURN_MOONS_LOADED == [601, 602]


def test_no_kernels_reach_cspyce() -> None:
    # The autouse fixtures replace cspyce.furnsh; confirm the guard is in place.
    with pytest.raises(AssertionError, match='tried to furnish a SPICE kernel'):
        cspyce.furnsh('x.bsp')

##########################################################################################
# _pds3_options_with_defaults()
##########################################################################################


@pytest.mark.parametrize(('options', 'expected'), [
    (None, {'method': 'strict', 'sources': False}),
    ({}, {'method': 'strict', 'sources': False}),
    ({'method': 'fast', 'sources': True}, {'method': 'fast', 'sources': True}),
    ({'expand': True}, {'expand': True, 'method': 'strict', 'sources': False}),
], ids=['none', 'empty', 'given', 'other-option'])
def test_pds3_options_with_defaults(options: dict[str, Any] | None,
                                    expected: dict[str, Any]) -> None:
    assert _pds3_options_with_defaults(options) == expected


@pytest.mark.parametrize(('options', 'message'), [
    ({'other': 1, 'expand': True}, 'invalid pds3_options: other'),
    ({'method': 'quick'}, "invalid PDS3 method in pds3_options: 'quick'"),
], ids=['unknown-option', 'unknown-method'])
def test_pds3_options_with_defaults_rejects_invalid_options(options: dict[str, Any],
                                                            message: str) -> None:
    with pytest.raises(OopsValueError, match=re.escape(message)):
        _pds3_options_with_defaults(options)


def test_pds3_options_with_defaults_copies_its_input() -> None:
    options = {'method': 'loose'}
    assert _pds3_options_with_defaults(options) is not options
    assert options == {'method': 'loose'}

##########################################################################################
# _fix_cassini_ring_target()
##########################################################################################


@pytest.mark.parametrize(('observation_id', 'tstart', 'expected'), [
    ('ISS_053RI_PHOTOMDRK002_PRIME', _Cassini.TOUR, 'SATURN_RING_PLANE'),
    ('ISS_C23RG_SPOKES001_PRIME', _Cassini.TOUR, 'SATURN_RING_PLANE'),
    ('ISS_C23RA_RINGS001_PRIME', _Cassini.TOUR - 1., 'JUPITER_RING_PLANE'),
    ('ISS_053EN_ENCELADUS001_PRIME', _Cassini.TOUR, 'ENCELADUS'),
    ('ISS_053RH_TEST001_PRIME', _Cassini.TOUR, 'ENCELADUS'),
    ('ISS_053RI', _Cassini.TOUR, 'ENCELADUS'),
    ('', _Cassini.TOUR, 'ENCELADUS'),
], ids=['ring-RI', 'ring-RG', 'jupiter-ring', 'not-ring', 'RH-not-ring', 'too-short',
        'empty'])
def test_fix_target(observation_id: str, tstart: float, expected: str) -> None:
    dict_ = {'OBSERVATION_ID': observation_id}
    assert _fix_cassini_ring_target('ENCELADUS', dict_, tstart) == expected


def test_fix_target_without_observation_id() -> None:
    target = _fix_cassini_ring_target('ENCELADUS', {}, _Cassini.TOUR)
    assert target == 'ENCELADUS'

##########################################################################################
# _cassini_obs_id_code()
##########################################################################################


@pytest.mark.parametrize(('obs_id', 'expected'), [
    ('ISS_053RI_PHOTOMDRK002_PRIME', 'PHOTOMDRK'),
    ('UVIS_034RI_ALPVIROCC001_PRIME', 'ALPVIROCC'),
    ('VIMS_000SA_TEST001_PRIME', 'TEST'),
    ('ISS_053RI', ''),
    ('NAC_053RI_PHOTOMDRK002_PRIME', ''),
], ids=['iss', 'uvis', 'vims', 'too-short', 'other-instrument'])
def test_cassini_obs_id_code(obs_id: str, expected: str) -> None:
    assert _cassini_obs_id_code(obs_id) == expected

##########################################################################################
# The cruise C kernels
##########################################################################################


def _month_of(iso: str) -> int:
    return int((julian.tdb_from_iso(iso) - _Cassini.TDB0) // _Cassini.DTDB)


def _filespecs(kernels: list[Any]) -> list[str]:
    return [kernel.filespec for kernel in kernels]


_CRUISE_MID_1999 = _month_of('1999-02-15T00:00:00')    # 99001_99093rc.bc alone
_RECONSTRUCTED_2003 = kernel_for_months('Cassini/CK-reconstructed/03236_04002ra.bc',
                                        _month_of('2003-08-24T12:00:00') + 0.1,
                                        _month_of('2004-01-02T12:00:00') + 0.1)


def test_cruise_kernels_are_listed_in_their_directory() -> None:
    kernels = _cruise_kernels()
    assert len(kernels) == 31
    assert kernels[0].filespec == 'Cassini/CK-cruise/97288_98002rc.bc'


def test_cruise_kernels_resolve_under_the_spice_path(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # spicedb resolves each filespec against the SPICE root that SPICE_PATH gives
    monkeypatch.setenv('SPICE_PATH', str(tmp_path))
    monkeypatch.setattr(spicedb, 'SPICE_PATH', None)
    monkeypatch.setattr(spicedb, 'SPICE_FILECACHE_PREFIX', None)
    expected = []
    for kernel in _cruise_kernels():
        path = tmp_path / 'Cassini' / 'CK-cruise' / kernel.filespec.rpartition('/')[2]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'')
        expected.append(path)
    prefix = spicedb.get_spice_filecache_prefix()
    assert [prefix.retrieve(kernel.filespec) for kernel in _cruise_kernels()] == expected


def test_cruise_kernels_reach_a_month_they_cover() -> None:
    _Cassini.initialize()
    assert _filespecs(_Cassini.CK_LIST[_CRUISE_MID_1999]) == [
        'Cassini/CK-cruise/99001_99093rc.bc']


def test_cruise_kernels_are_loaded_whatever_the_date() -> None:
    # No release date is known for them, so no date leaves one out
    _Cassini.initialize(asof='1997-01-01')
    assert _filespecs(_Cassini.CK_LIST[_CRUISE_MID_1999]) == [
        'Cassini/CK-cruise/99001_99093rc.bc']


def test_cruise_kernels_miss_a_month_they_do_not_cover() -> None:
    _Cassini.initialize()
    assert _Cassini.CK_LIST[_month_of('2010-06-15T00:00:00')] == []


@pytest.mark.parametrize('ck', ['predicted', 'none'])
def test_cruise_kernels_only_with_reconstructed_pointing(ck: str) -> None:
    _Cassini.initialize(ck=ck)
    assert _Cassini.CK_LIST[_CRUISE_MID_1999] == []


def test_cruise_kernels_come_before_reconstructed_kernels(
        fake_spicedb: FakeSpiceDB) -> None:
    fake_spicedb.ck_kernels = {'CAS-CK-RECONSTRUCTED': [_RECONSTRUCTED_2003]}
    _Cassini.initialize()
    month = _month_of('2003-11-15T00:00:00')
    assert _filespecs(_Cassini.CK_LIST[month])[-1] == _RECONSTRUCTED_2003.filespec


def test_reconstructed_kernel_is_furnished_after_a_new_cruise_kernel(
        fake_spicedb: FakeSpiceDB) -> None:
    # The reconstructed kernel, furnished for September 2003, is furnished again after the
    # cruise kernels that November adds, so that it keeps its precedence
    fake_spicedb.ck_kernels = {'CAS-CK-RECONSTRUCTED': [_RECONSTRUCTED_2003]}
    _Cassini.initialize()
    _Cassini.load_ck(julian.tdb_from_iso('2003-09-15T00:00:00'))
    _Cassini.load_ck(julian.tdb_from_iso('2003-11-15T00:00:00'))
    assert fake_spicedb.furnished()[-1] == _RECONSTRUCTED_2003.filespec


def _load_order(fake_spicedb: FakeSpiceDB) -> list[str]:
    # The furnished filespecs from first to last, each placed where it was furnished last
    order: list[str] = []
    for filespec in fake_spicedb.furnished():
        if filespec in order:
            order.remove(filespec)
        order.append(filespec)
    return order


def test_reconstructed_kernel_wins_after_a_month_with_no_new_kernel(
        fake_spicedb: FakeSpiceDB) -> None:
    # November 2003 loads first; July then adds a cruise kernel that also covers
    # September, and September, which brings no new kernel, loads last
    fake_spicedb.ck_kernels = {'CAS-CK-RECONSTRUCTED': [_RECONSTRUCTED_2003]}
    _Cassini.initialize()
    for iso in ('2003-11-15T00:00:00', '2003-07-20T00:00:00', '2003-09-15T00:00:00'):
        _Cassini.load_ck(julian.tdb_from_iso(iso))
    tdb = julian.tdb_from_iso('2003-09-15T00:00:00')
    covering = {kernel.filespec for kernel in _cruise_kernels() + [_RECONSTRUCTED_2003]
                if julian.tdb_from_iso(kernel.start_time) <= tdb
                <= julian.tdb_from_iso(kernel.stop_time)}
    assert [filespec for filespec in _load_order(fake_spicedb)
            if filespec in covering][-1] == _RECONSTRUCTED_2003.filespec


def test_load_kernels_furnishes_again_after_a_new_kernel(
        fake_spicedb: FakeSpiceDB) -> None:
    # The later kernel, furnished for month 10, follows the new kernel of month 11 in the
    # full list, so it is furnished again although month 11 does not list it
    (early, later) = (FakeKernel('early.bc'), FakeKernel('later.bc'))
    _Cassini.load_kernels(tdb_in_month(10.5), tdb_in_month(11.5),
                          np.zeros(_Cassini.MONTHS, dtype='bool'), [early, later],
                          _month_lists({10: [later], 11: [early]}), {})
    assert fake_spicedb.furnished() == ['later.bc', 'early.bc', 'later.bc']


def test_load_kernels_furnishes_in_order(fake_spicedb: FakeSpiceDB) -> None:
    _load(tdb_in_month(10.5), tdb_in_month(10.5), np.zeros(_Cassini.MONTHS, dtype='bool'),
          _month_lists({10: [FakeKernel('a.bc')]}), {})
    assert fake_spicedb.named('furnish_kernels')[0][1] == {'fast': False}

##########################################################################################
# Clock counts
##########################################################################################


def test_tdb_from_sclk(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, str]] = []

    def scs2e(code: int, count: str) -> float:
        calls.append((code, count))
        return 12.5

    monkeypatch.setattr(cspyce, 'scs2e', scs2e)
    assert _tdb_from_sclk('1294562649.000') == 12.5
    assert calls == [(-82, '1294562649.000')]


def test_sclk_from_tdb_drops_the_partition() -> None:
    assert _sclk_from_tdb(1294562649.) == '1294562649.000'

##########################################################################################
# Reading labels and image files
##########################################################################################


@pytest.mark.parametrize(('error', 'expected', 'message'), [
    (KeyError('START_TIME'), HostFormatError, "x.LBL: KeyError: 'START_TIME'"),
    (ValueError('bad'), HostFormatError, 'x.LBL: ValueError: bad'),
    (VicarError('bad header'), VicarHostError, 'x.LBL: bad header'),
], ids=['key', 'value', 'vicar'])
def test_file_errors_names_the_file(error: Exception, expected: type[Exception],
                                    message: str) -> None:
    with pytest.raises(expected, match=re.escape(message)), _file_errors('x.LBL'):
        raise error


@pytest.mark.parametrize('error', [
    KeyError('SPICE(CKINSUFFDATA) -- pxform -- no pointing'),
    WrongHostError('not a Cassini ISS PDS3 label'),
    OopsValueError('invalid timeshift letters: X'),
    RuntimeError('other'),
], ids=['spice', 'host', 'oops', 'other'])
def test_file_errors_passes_other_errors(error: Exception) -> None:
    with pytest.raises(type(error)) as info, _file_errors('x.LBL'):
        raise error
    assert info.value is error


@pytest.mark.parametrize(('value', 'fill', 'expected'), [
    (None, False, True),
    (' unk ', False, True),
    ('SATURN', False, False),
    (True, False, False),
    (-999., True, True),
    (-999., False, False),
    (['N/A', 'NULL'], False, True),
    (['N/A', 1], False, False),
    ([], False, False),
    ({'A': 1}, False, False),
], ids=['none', 'null-text', 'text', 'bool', 'fill', 'not-fill', 'null-list',
        'mixed-list', 'empty-list', 'dict'])
def test_is_null(value: Any, fill: bool, expected: bool) -> None:
    assert _is_null(value, fill) is expected


def test_without_nulls() -> None:
    dict_ = {'A': 'UNK', 'B': [1., -999.], 'C': {'D': 'N/A', 'E': 2}, 'F': -999.}
    assert _without_nulls(dict_, frozenset({'B'})) == {'B': [1., None], 'C': {'E': 2},
                                                       'F': -999.}


def test_metadata_subfields() -> None:
    meta = {'TARGET_NAME': 'SATURN', 'OBSERVATION_ID': 'X'}
    assert _metadata_subfields(meta) == {'dict': meta, 'ck_object_id': -82000,
                                         'ck_sclk_id': -82,
                                         'spice_frame_is_frozen': False,
                                         'label_target': 'SATURN', 'observation_id': 'X'}


def test_metadata_subfields_without_items() -> None:
    assert 'label_target' not in _metadata_subfields({})

##########################################################################################
# Times
##########################################################################################

_PLUS_5 = datetime.timezone(datetime.timedelta(hours=5))


@pytest.mark.parametrize(('value', 'expected'), [
    (datetime.datetime(2005, 1, 16, 13, 1, 59, 864000), '2005-01-16T13:01:59.864Z'),
    (datetime.datetime(2005, 1, 17, 9, 46, 41), '2005-01-17T09:46:41.000Z'),
    (datetime.datetime(2005, 1, 17, 9, 46, 41, 864500), '2005-01-17T09:46:41.865Z'),
    (datetime.datetime(2005, 1, 17, 23, 59, 59, 999600), '2005-01-18T00:00:00.000Z'),
    (datetime.datetime(2005, 12, 31, 23, 59, 59, 999600), '2005-12-31T23:59:60.000Z'),
    (datetime.datetime(2005, 1, 17, 2, 0, tzinfo=_PLUS_5), '2005-01-16T21:00:00.000Z'),
    (datetime.date(2005, 1, 17), '2005-01-17'),
    (datetime.time(9, 46, 41, 864000), '09:46:41.864Z'),
    (datetime.time(2, 0, tzinfo=_PLUS_5), '21:00:00.000Z'),
    ('2004-037T02:07:06.418Z', '2004-037T02:07:06.418Z'),
    (1294562649, 1294562649),
], ids=['datetime', 'to-the-second', 'half-a-millisecond', 'into-the-next-day',
        'into-a-leap-second', 'time-zone', 'date', 'time-of-day',
        'time-of-day-with-time-zone', 'text', 'not-a-time'])
def test_iso_times(value: Any, expected: Any) -> None:
    assert _iso_times(value) == expected


@pytest.mark.parametrize(('text', 'expected'), [
    ('2004-037T02:07:06.418Z', '2004-02-06T02:07:06.418Z'),
    ('2000-157T20:23:28.509', '2000-06-05T20:23:28.509Z'),
    ('2005-01-17T09:46:41', '2005-01-17T09:46:41.000Z'),
    ('2005-01-17T09:46:41.5', '2005-01-17T09:46:41.500Z'),
    ('2005-01-17T09:46:41.8645', '2005-01-17T09:46:41.865Z'),
    ('2005-01-17T09:46:41.86449', '2005-01-17T09:46:41.864Z'),
    ('2005-365T23:59:60.250Z', '2005-12-31T23:59:60.250Z'),
    ('0000-000T00:00:00.000Z', '0000-000T00:00:00.000Z'),
    ('2005-02-29T00:00:00.000', '2005-02-29T00:00:00.000'),
    ('2005-01-17T24:00:00.000', '2005-01-17T24:00:00.000'),
    ('2005-01-17T09:60:00.000', '2005-01-17T09:60:00.000'),
    ('2005-01-17T09:46:60.000', '2005-01-17T09:46:60.000'),
    ('Zeta 1Z', 'Zeta 1Z'),
], ids=['day-of-year', 'without-z', 'to-the-second', 'one-decimal', 'rounded-up',
        'rounded-down', 'leap-second', 'day-000', 'february-29', 'hour-24', 'minute-60',
        'second-60', 'not-a-time'])
def test_iso_times_of_text(text: str, expected: str) -> None:
    assert _iso_times(text, text=True) == expected


def test_iso_times_of_text_is_plain_text() -> None:
    assert type(_iso_times(np.str_('2004-037T02:07:06.418'), text=True)) is str


def test_iso_times_in_containers() -> None:
    time = datetime.datetime(2005, 1, 17, 9, 46, 41)
    text = '2005-01-17T09:46:41.000Z'
    value = {'QUBE': {'START_TIME': time}, 'LIST': [time], 'TUPLE': (time,),
             'SET': {time}}
    assert _iso_times(value) == {'QUBE': {'START_TIME': text}, 'LIST': [text],
                                 'TUPLE': (text,), 'SET': {text}}


def test_iso_times_leaves_its_input_unchanged() -> None:
    time = datetime.datetime(2005, 1, 17, 9, 46, 41)
    value = {'QUBE': {'START_TIME': time}}
    _iso_times(value)
    assert value == {'QUBE': {'START_TIME': time}}


def _row(**changes: Any) -> dict[str, Any]:
    """An index row with START_TIME, STOP_TIME and another time, and the masks."""

    row = {'START_TIME': '2004-037T02:07:06.418', 'START_TIME_mask': False,
           'STOP_TIME': '2004-037T02:07:06.498', 'STOP_TIME_mask': False,
           'IMAGE_TIME': '2004-037T02:07:06.498', 'IMAGE_TIME_mask': False}
    row.update(changes)
    return row


@pytest.mark.parametrize(('key', 'expected'), [
    ('START_TIME', '2004-02-06T02:07:06.418Z'),
    ('STOP_TIME', '2004-02-06T02:07:06.498Z'),
    ('IMAGE_TIME', '2004-037T02:07:06.498'),
    ('START_TIME_mask', False),
], ids=['start', 'stop', 'other-column', 'mask'])
def test_iso_row_times(key: str, expected: Any) -> None:
    assert _iso_row_times(_row())[key] == expected


def test_iso_row_times_leaves_a_masked_value() -> None:
    row = _row(STOP_TIME='1900-001T00:00:00.000', STOP_TIME_mask=True)
    assert _iso_row_times(row)['STOP_TIME'] == '1900-001T00:00:00.000'


def test_iso_row_times_without_the_columns() -> None:
    assert _iso_row_times({'IMAGE_TIME': '2004-037T02:07:06.498'}) == {
        'IMAGE_TIME': '2004-037T02:07:06.498'}


def test_iso_row_times_leaves_the_row_unchanged() -> None:
    row = _row()
    _iso_row_times(row)
    assert row == _row()

##########################################################################################
