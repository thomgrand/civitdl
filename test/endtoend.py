import unittest
import subprocess
import os
import sys
import shutil
from pathlib import Path
import traceback

from dotenv import load_dotenv

# TODO: Store api key securely

# This end to end testing will mainly ensure that no program crashing bugs exist. This testing does not guarantee the program will download the correct data.

## Variables ##

root_dirpath = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

model_dirpath = os.path.join(root_dirpath, 'test', 'models')

batch_data_dirpath = os.path.join(root_dirpath, 'test', 'data')

testlog_filepath = os.path.join(root_dirpath, 'test', 'models', 'testlog.txt')

config_testlog_filepath = os.path.join(
    root_dirpath, 'test', 'models', 'config_testlog.txt')

test_failed = False


civitdl_test_no = 0
civitdl_error_test_no = 0
civitconfig_test_no = 0
civitconfig_error_test_no = 0

# -- Locate the repo's .venv interpreter (avoid dependency on PATH / testvenv) --
# First check if we are already running from within the .venv
_venv_python = sys.executable
# If we are not inside the repo .venv, find it
_expected_venv = os.path.join(root_dirpath, '.venv', 'Scripts', 'python.exe')
if os.name != 'nt':
    _expected_venv = os.path.join(root_dirpath, '.venv', 'bin', 'python')
if os.path.isfile(_expected_venv):
    _venv_python = _expected_venv

_venv_pip = os.path.join(os.path.dirname(_venv_python), 'pip')

# -- Use pip-installed entry point scripts (not `python -m`) for reliability --
_venv_bin = os.path.dirname(_venv_python)
_civitdl_exe = os.path.join(_venv_bin, 'civitdl.exe') if os.name == 'nt' else os.path.join(_venv_bin, 'civitdl')
_civitconfig_exe = os.path.join(_venv_bin, 'civitconfig.exe') if os.name == 'nt' else os.path.join(_venv_bin, 'civitconfig')
# Fallback: use installed exe scripts; if not found, fall back to python -m
if not os.path.isfile(_civitdl_exe):
    _civitdl_exe = [_venv_python, '-m', 'civitdl']
if not os.path.isfile(_civitconfig_exe):
    _civitconfig_exe = [_venv_python, '-m', 'civitconfig']


def _utf8_run(*args, **kwargs):
    """Run a subprocess and decode stdout/stderr as UTF-8, never the
    locale-dependent ANSI codepage (cp1252 on Windows)."""
    # Force binary capture and decode as UTF-8 ourselves so that any
    # non-ASCII bytes (model names, API responses, etc.) never cause a
    # UnicodeDecodeError.
    kwargs.pop('text', None)
    kwargs.pop('encoding', None)
    kwargs.pop('universal_newlines', None)
    capture = kwargs.pop('capture_output', None)
    # Only set stdout/stderr to PIPE if caller did not already supply them
    # (e.g. stdout=subprocess.DEVNULL in setup).
    if capture:
        kwargs.setdefault('stdout', subprocess.PIPE)
        kwargs.setdefault('stderr', subprocess.PIPE)

    # Ensure child Python processes use UTF-8 for stdio on Windows so that
    # non-ASCII model names, API responses, etc. never trigger a
    # UnicodeDecodeError from the console codepage (e.g. cp1252).
    env = kwargs.get('env', None)
    if env is None:
        env = os.environ.copy()
        kwargs['env'] = env
    env.setdefault('PYTHONUTF8', '1')

    result = subprocess.run(*args, **kwargs)
    # Decode both streams as UTF-8 with error replacement as a safety net
    # Also handle None (e.g. when stdout=subprocess.DEVNULL or not captured).
    if result.stdout is None:
        result.stdout = ''
    elif isinstance(result.stdout, bytes):
        result.stdout = result.stdout.decode('utf-8', errors='replace')
    if result.stderr is None:
        result.stderr = ''
    elif isinstance(result.stderr, bytes):
        result.stderr = result.stderr.decode('utf-8', errors='replace')
    return result


## Helpers ##

def run_civitdl(sources, path, options=[], show_error=True):
    with open(testlog_filepath, 'a', encoding='UTF-8') as file:
        cmd = [_venv_python, '-m', 'civitdl', *sources,
               str(Path(os.path.join(model_dirpath, path)).resolve()),
               *options, '--verbose']
        result = _utf8_run(cmd)

        file.write(result.stdout)

        if result.returncode != 0:
            if show_error:
                print(f'Return Code: {result.returncode}')
                print(f'Stderr: {result.stderr}')
            raise Exception(result.stderr or f'Return code {result.returncode}')
        else:
            return result


def run_civitconfig(subcommand, options=[], show_error=True):
    with open(config_testlog_filepath, 'a', encoding='UTF-8') as file:
        cmd = [_venv_python, '-m', 'civitconfig', subcommand, *options, '--verbose']
        result = _utf8_run(cmd)

        file.write(result.stdout)

        if result.returncode != 0:
            if show_error:
                print(f'Return Code: {result.returncode}')
                print(f'Stderr: {result.stderr}')
            raise Exception(result.stderr or f'Return code {result.returncode}')
        else:
            return result


def civitdl_test(sources, options=[]):
    global civitdl_test_no
    civitdl_test_no += 1
    try:
        print(f'Civitdl General Test {civitdl_test_no}:')
        res = run_civitdl(sources, f'./general/test{civitdl_test_no}', options)
        print(f'Civitdl General Test {civitdl_test_no} success!')
    except Exception as e:
        print(f'Civitdl General Test {civitdl_test_no} failed!')
        global test_failed
        test_failed = True


def civitdl_error_test(sources, options=[]):
    global civitdl_error_test_no
    civitdl_error_test_no += 1
    try:
        print(f'Civitdl Error Test {civitdl_error_test_no}:')
        res = run_civitdl(sources, './error', options, show_error=False)
        print(f'Civitdl Error Test {civitdl_error_test_no} failed!')
        global test_failed
        test_failed = True
    except Exception as e:
        # traceback.print_exc()
        # print(e)
        print(f'Civitdl Error Test {civitdl_error_test_no} success!')


def civitconfig_test(subcommand, options=[]):
    global civitconfig_test_no
    civitconfig_test_no += 1
    try:
        print(f'Civitconfig General Test {civitconfig_test_no}:')
        res = run_civitconfig(subcommand, options)
        print(f'Civitconfig General Test {civitconfig_test_no} success!')
    except:
        print(f'Civitconfig General Test {civitconfig_test_no} failed!')
        global test_failed
        test_failed = True


def civitconfig_error_test(subcommand, options=[]):
    global civitconfig_error_test_no
    civitconfig_error_test_no += 1
    try:
        print(f'Civitconfig Error Test {civitconfig_error_test_no}:')
        res = run_civitconfig(subcommand, options, show_error=False)
        print(f'Civitconfig Error Test {civitconfig_error_test_no} failed!')
        test_failed = True
    except Exception as e:
        # traceback.print_exc()
        # print(e)
        print(f'Civitconfig Error Test {civitconfig_error_test_no} success!')


## Setup ##
print('Starting Setup')
os.makedirs(model_dirpath, exist_ok=True)

load_dotenv(os.path.join(root_dirpath, '.env'))  # for local testing

api_key = os.environ.get('API_KEY')
if api_key is None or api_key == '':
    print('Please provide an api key before running the tests.')
    exit(1)

_utf8_run([_venv_python, '-m', 'civitconfig', 'default', '--api-key', api_key, '--verbose'],
          stdout=subprocess.DEVNULL, capture_output=False)

## Tests ##
print('Starting Tests')

civitconfig_test('default', ['--no-with-color'])

civitdl_test(['123456'], ['--limit-rate', '1M',
             '--max-images', '20', '--nsfw-mode', '0'])
civitdl_test(['123456', '23456'], ['--sorter', 'tags',
             '--max-images', '20', '--nsfw-mode', '1'])
civitdl_test([os.path.join(batch_data_dirpath,
                           'batchtest1.txt')])
civitdl_test(['123456'], ['--no-with-prompt', '--pause-time', '5'])
civitdl_test(['https://civitai.com/api/download/models/317633'])
civitdl_test(['123456'], ['--with-color'])

civitconfig_test('default')
civitconfig_test('sorter')
civitconfig_test('alias')
civitconfig_test('default', ['--sorter', 'tags',
                 '--limit-rate', '10M', '--without-model'])
civitconfig_test('default', ['--sorter', 'basic',
                 '--limit-rate', '0', '--no-without-model'])
civitconfig_test('default', ['--with-color'])
civitconfig_test('default', ['--no-with-color'])

civitconfig_test('sorter', ['--add', 'alpha',
                 os.path.join(batch_data_dirpath, 'sort.py')])
civitconfig_test('default', ['--sorter', 'alpha'])
civitconfig_test('sorter', ['--delete', 'alpha'])
civitconfig_error_test('default', ['--sorter', 'alpha'])
civitconfig_test('alias', ['--add', 'test', './models'])
civitconfig_test('alias', ['--add', 'test2', 'test2/goforit'])
civitconfig_test('alias', ['--delete', 'test'])
civitconfig_test('alias', ['--delete', 'test2'])

civitdl_test(['123456'])
civitconfig_test('default', ['--with-color'])

civitdl_test(['https://civitai.red/models/123456'],
             ['--without-model', '--max-images', '1'])
civitdl_test(['urn:air:sd:ckpt:civitai:123456@134605'],
             ['--without-model', '--max-images', '1'])
civitdl_test(['https://civitai.com/api/download/models/134605?fileId=98218'],
             ['--without-model', '--max-images', '1'])

## Clean up ##
print('Starting Cleaning')

# (no testvenv to clean — using repo .venv directly)


if test_failed:
    print('End to End Test Failed!')
    exit(1)
else:
    print('End to End Test Success!')
    exit(0)
