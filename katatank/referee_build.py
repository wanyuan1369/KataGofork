"""Build the supplied referee, preserving its original archive byte for byte."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ARCHIVE=Path(__file__).with_name("vendor")/"referee-source.zip"
ARCHIVE_SHA="3559de0ed936e3ff94bc11a3e3789a4fbd6447ce37cb6c4758c1b32b4cbeaa22"
SOURCE_SHA={
    "referee.c":"8aec1f3d28cf2a123e7eed224cb9555178bba1250bb5078435d832e46341f891",
    "referee.py":"5d0c91b290b11794a19aab57952ec173e9da9663e305b4d2a2e7b21a65cf41be",
    "check_rules.py":"339522056e8805730c35d9f6668c89632839fdc64c62850cdf0cfa928dcca74b",
}
def checked(data,sha):
    if hashlib.sha256(data).hexdigest()!=sha:
        raise RuntimeError("source checksum mismatch")
    return data

def build(directory):
    directory=Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    checked(ARCHIVE.read_bytes(),ARCHIVE_SHA)
    with zipfile.ZipFile(ARCHIVE) as z:
        for name,sha in SOURCE_SHA.items():
            (directory/name).write_bytes(checked(z.read(name),sha))
    # Only a Linux module-name compatibility patch, applied to build copy.
    wrapper=directory/"referee.py"
    original=wrapper.read_bytes()
    patched=original.replace(b"else 'referee.so'",b"else 'libreferee.so'")
    if patched==original:raise RuntimeError("expected Linux patch not found")
    wrapper.write_bytes(patched)
    subprocess.run(["gcc","-O3","-shared","-fPIC",str(directory/"referee.c"),
                    "-o",str(directory/"libreferee.so"),"-lm"],check=True)
    return directory

def run_vendor_tests():
    with tempfile.TemporaryDirectory(prefix="katatank-referee-") as d:
        build(d)
        subprocess.run([sys.executable,"-m","unittest","check_rules","-v"],cwd=d,check=True)

_module=None
_temp=None
def load():
    global _module,_temp
    if _module is None:
        _temp=tempfile.TemporaryDirectory(prefix="katatank-referee-")
        p=build(_temp.name)/"referee.py"
        spec=importlib.util.spec_from_file_location("katatank_vendor_referee",p)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _module=module
    return _module

if __name__=="__main__":run_vendor_tests()
