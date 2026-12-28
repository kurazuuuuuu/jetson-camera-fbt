#!/bin/bash
# Builds the Windows driver zip, plus a native .so used by driver/test.
# Raise driver/VERSION with every change: PC, web page and log show it.
set -euo pipefail
cd "$(dirname "$0")"
V=$(tr -d '[:space:]' < VERSION)
[[ $V =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]] || { echo "driver/VERSION must look like 1.2.3" >&2; exit 1; }
cp VERSION pkg/fbt/VERSION
sed -i 's/\r*$/\r/' pkg/*.bat pkg/fbt/VERSION
SUM=$(find driver.cpp openvr pkg -type f ! -name '*.dll' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
mkdir -p ../target ../dist
if read -r OLDV OLDSUM 2>/dev/null < ../dist/fbt-driver.version && [ "$OLDV" = "$V" ] && [ "$OLDSUM" != "$SUM" ]; then
    echo "The driver changed since $V was built: raise driver/VERSION first." >&2
    exit 1
fi
CXX=/mnt/nas/toolchain/mingw/usr/bin/x86_64-w64-mingw32-g++-win32
D=-DFBT_VERSION="\"$V\""
$CXX -std=c++14 -O2 -Wall "$D" -D_WIN32_WINNT=0x0601 -shared -static -s driver.cpp -o pkg/fbt/bin/win64/driver_fbt.dll -lws2_32
g++ -std=c++14 -O2 -Wall "$D" -shared -fPIC driver.cpp -o ../target/driver_fbt.so
python3 - "$V" <<'P'
import os, sys, zipfile
top = "fbt-driver-" + sys.argv[1]
with zipfile.ZipFile("../dist/fbt-driver.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk("pkg"):
        for f in sorted(fs):
            p = os.path.join(d, f)
            # Stored, so that the web server can fill in the addresses at download time (src/web.rs).
            how = zipfile.ZIP_STORED if f.endswith(".vrsettings") else None
            z.write(p, os.path.join(top, os.path.relpath(p, "pkg")), how)
P
echo "$V $SUM" > ../dist/fbt-driver.version
echo "driver $V"
ls -l ../dist
