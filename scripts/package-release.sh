#!/usr/bin/env bash
set -euo pipefail

TARGET=${1:?usage: package-release.sh <rust-target> <sherpa-asset>}
SHERPA_ASSET=${2:?usage: package-release.sh <rust-target> <sherpa-asset>}
SHERPA_VERSION=1.13.4
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PACKAGE_NAME="sayit-${TARGET}"
STAGE="$ROOT_DIR/dist/$PACKAGE_NAME"
ARCHIVE="$ROOT_DIR/dist/$SHERPA_ASSET"

case "$SHERPA_ASSET" in
  sherpa-onnx-v1.13.4-linux-x64-shared.tar.bz2)
    SHERPA_SHA256=18887dc13c7d313d0e0f6c164ed31715c27c1c2c4f71acd7c0147dc84cf02514
    ;;
  sherpa-onnx-v1.13.4-win-x64-shared-MT-Release.tar.bz2)
    SHERPA_SHA256=c312b30e55258d291067537ce4a6f90e155f1c16b6a10381a5729924e98b7879
    ;;
  *)
    echo "Unsupported or unpinned sherpa-onnx release asset: $SHERPA_ASSET" >&2
    exit 1
    ;;
esac

verify_sha256() {
  expected=$1
  file=$2
  actual=$(sha256sum "$file" | cut -d ' ' -f 1)
  if [ "$actual" != "$expected" ]; then
    echo "SHA-256 mismatch for $file: expected $expected, received $actual" >&2
    exit 1
  fi
}

rm -rf "$STAGE"
mkdir -p "$STAGE/runtime" "$STAGE/icons" "$ROOT_DIR/dist"
cargo build --release --locked --target "$TARGET" --manifest-path "$ROOT_DIR/Cargo.toml"

case "$TARGET" in
  *windows*) APP_BINARY=sayit.exe; SERVICE_BINARY=sayit-service.exe; DESKTOP_BINARY=sayit-desktop.exe; INFERENCE_BINARY=sayit-inference-worker.exe ;;
  *) APP_BINARY=sayit; SERVICE_BINARY=sayit-service; DESKTOP_BINARY=sayit-desktop; INFERENCE_BINARY=sayit-inference-worker ;;
esac
cp "$ROOT_DIR/target/$TARGET/release/$APP_BINARY" "$STAGE/"
cp "$ROOT_DIR/target/$TARGET/release/$SERVICE_BINARY" "$STAGE/"
cp "$ROOT_DIR/target/$TARGET/release/$DESKTOP_BINARY" "$STAGE/"
cp "$ROOT_DIR/target/$TARGET/release/$INFERENCE_BINARY" "$STAGE/"
cp "$ROOT_DIR/LICENSE" "$ROOT_DIR/README.md" "$STAGE/"
mkdir -p "$STAGE/skills/sayit"
cp "$ROOT_DIR/skills/sayit/SKILL.md" "$STAGE/skills/sayit/SKILL.md"
cp "$ROOT_DIR/apps/desktop/src-tauri/icons/icon.ico" "$STAGE/icons/"

curl --fail --location --retry 3 \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VERSION}/${SHERPA_ASSET}" \
  --output "$ARCHIVE"
verify_sha256 "$SHERPA_SHA256" "$ARCHIVE"
tar -xjf "$ARCHIVE" -C "$STAGE/runtime" --strip-components=1
mkdir -p "$STAGE/runtime/generative"
cp "$ROOT_DIR/runtime/qwen_worker.py" "$STAGE/runtime/generative/"
cp "$ROOT_DIR/runtime/qwen-runtime/pyproject.toml" \
  "$ROOT_DIR/runtime/qwen-runtime/uv.lock" "$STAGE/runtime/generative/"
rm "$ARCHIVE"

# The native worker uses its own pinned runtime, isolated from sherpa's library ABI.
# Official Microsoft NuGet package (byte-for-byte identical 1.24.2 native libraries).
NATIVE_VERSION=1.24.2
NATIVE_ASSET="microsoft.ml.onnxruntime.${NATIVE_VERSION}.nupkg"
NATIVE_SHA256=782564d3d68e87269ea1812cc94710ad06fe014faf093f01a6f89d0bd58719d3
NATIVE_ARCHIVE="$ROOT_DIR/dist/$NATIVE_ASSET"
NATIVE_EXTRACT="$ROOT_DIR/dist/native-runtime-extract"
rm -rf "$NATIVE_EXTRACT"
mkdir -p "$STAGE/runtime/native/lib"
curl --fail --location --retry 3 \
  "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${NATIVE_VERSION}/${NATIVE_ASSET}" \
  --output "$NATIVE_ARCHIVE"
verify_sha256 "$NATIVE_SHA256" "$NATIVE_ARCHIVE"
if [[ "$TARGET" == *windows* ]]; then
  7z x -y "$NATIVE_ARCHIVE" "-o$NATIVE_EXTRACT" >/dev/null
  cp -a "$NATIVE_EXTRACT/runtimes/win-x64/native/"*.dll "$STAGE/runtime/native/lib/"
  cp "$NATIVE_EXTRACT/LICENSE" "$NATIVE_EXTRACT/ThirdPartyNotices.txt" "$STAGE/runtime/native/"
else
  python3 - "$NATIVE_ARCHIVE" "$STAGE/runtime/native" "$NATIVE_VERSION" <<'PY'
import os, shutil, sys, zipfile
from pathlib import Path

archive, dest_str, version = sys.argv[1], sys.argv[2], sys.argv[3]
dest = Path(dest_str)
lib_dir = dest / "lib"
lib_dir.mkdir(parents=True, exist_ok=True)
prefix = "runtimes/linux-x64/native/"
with zipfile.ZipFile(archive) as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        if info.filename in ("LICENSE", "ThirdPartyNotices.txt"):
            with zf.open(info) as src, (dest / info.filename).open("wb") as dst:
                shutil.copyfileobj(src, dst)
        elif info.filename.startswith(prefix) and info.filename.endswith(".so"):
            name = Path(info.filename).name
            target_name = f"libonnxruntime.so.{version}" if name == "libonnxruntime.so" else name
            target = lib_dir / target_name
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            os.chmod(target, 0o755)
os.symlink(f"libonnxruntime.so.{version}", lib_dir / "libonnxruntime.so.1")
os.symlink("libonnxruntime.so.1", lib_dir / "libonnxruntime.so")
PY
fi
rm -rf "$NATIVE_EXTRACT" "$NATIVE_ARCHIVE"
cp "$ROOT_DIR/crates/core/data/QWEN-ONNX-NOTICE.txt" "$ROOT_DIR/crates/core/data/Apache-2.0.txt" "$STAGE/"
cp "$ROOT_DIR/crates/service/vendor/sonic/README.md" "$STAGE/SONIC-NOTICE.txt"
cp "$ROOT_DIR/crates/service/vendor/sonic/LICENSE" "$STAGE/SONIC-LICENSE.txt"
cp "$ROOT_DIR/crates/core/data/PHONON-NOTICE.txt" "$ROOT_DIR/crates/core/data/PHONON-LICENSE.txt" "$STAGE/"

if [[ "$TARGET" == *windows* ]]; then
  cp "$ROOT_DIR/packaging/setup.ps1" "$STAGE/"
  WINDOWS_STAGE=$(cygpath -w "$STAGE")
  WINDOWS_CRT_SCRIPT=$(cygpath -w "$ROOT_DIR/scripts/bundle-windows-crt.ps1")
  powershell -NoProfile -ExecutionPolicy Bypass -File "$WINDOWS_CRT_SCRIPT" -Stage "$WINDOWS_STAGE"
  (cd "$ROOT_DIR/dist" && 7z a -tzip "$PACKAGE_NAME.zip" "$PACKAGE_NAME" >/dev/null)
  WINDOWS_OUTPUT=$(cygpath -w "$ROOT_DIR/dist")
  WINDOWS_ISS=$(cygpath -w "$ROOT_DIR/packaging/windows-installer.iss")
  STR_STAGE="$WINDOWS_STAGE" STR_OUTPUT="$WINDOWS_OUTPUT" STR_ISS="$WINDOWS_ISS" powershell -NoProfile -Command \
    '$compiler = (Get-Command ISCC.exe -ErrorAction Stop).Source; & $compiler "/DStage=$env:STR_STAGE" "/DOutputDir=$env:STR_OUTPUT" $env:STR_ISS; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }'
else
  cp "$ROOT_DIR/packaging/setup.sh" "$STAGE/"
  chmod +x "$STAGE/setup.sh" "$STAGE/sayit" "$STAGE/sayit-service" "$STAGE/sayit-desktop" "$STAGE/sayit-inference-worker"
  tar -czf "$ROOT_DIR/dist/$PACKAGE_NAME.tar.gz" -C "$ROOT_DIR/dist" "$PACKAGE_NAME"

  VERSION=$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/Cargo.toml" | head -n 1)
  DEB_ROOT="$ROOT_DIR/dist/deb-root"
  rm -rf "$DEB_ROOT"
  mkdir -p \
    "$DEB_ROOT/DEBIAN" \
    "$DEB_ROOT/opt/sayit" \
    "$DEB_ROOT/usr/bin" \
    "$DEB_ROOT/usr/lib/systemd/user" \
    "$DEB_ROOT/usr/share/applications" \
    "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps"
  cp -a "$STAGE/runtime" "$DEB_ROOT/opt/sayit/"
  cp -a "$STAGE/skills" "$DEB_ROOT/opt/sayit/"
  cp "$STAGE/sayit" "$STAGE/sayit-service" "$STAGE/sayit-desktop" "$STAGE/sayit-inference-worker" \
    "$STAGE/LICENSE" "$STAGE/README.md" "$DEB_ROOT/opt/sayit/"
  cp "$STAGE/Apache-2.0.txt" "$STAGE/QWEN-ONNX-NOTICE.txt" "$DEB_ROOT/opt/sayit/"
  cp "$STAGE/SONIC-NOTICE.txt" "$STAGE/SONIC-LICENSE.txt" "$DEB_ROOT/opt/sayit/"
  cp "$STAGE/PHONON-NOTICE.txt" "$STAGE/PHONON-LICENSE.txt" "$DEB_ROOT/opt/sayit/"
  cp "$ROOT_DIR/packaging/linux/sayit.service" \
    "$ROOT_DIR/packaging/linux/sayit-desktop.service" \
    "$DEB_ROOT/usr/lib/systemd/user/"
  cp "$ROOT_DIR/packaging/linux/sayit-launcher" "$DEB_ROOT/usr/bin/sayit-desktop"
  cp "$ROOT_DIR/packaging/linux/sayit.desktop" "$DEB_ROOT/usr/share/applications/"
  cp "$ROOT_DIR/apps/desktop/src-tauri/icons/icon.png" \
    "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps/sayit.png"
  ln -s /opt/sayit/sayit "$DEB_ROOT/usr/bin/sayit"
  chmod 755 "$DEB_ROOT/opt/sayit/sayit" \
    "$DEB_ROOT/opt/sayit/sayit-service" \
    "$DEB_ROOT/opt/sayit/sayit-desktop" \
    "$DEB_ROOT/opt/sayit/sayit-inference-worker" \
    "$DEB_ROOT/usr/bin/sayit-desktop"
  chmod 644 "$DEB_ROOT/opt/sayit/LICENSE" "$DEB_ROOT/opt/sayit/README.md" \
    "$DEB_ROOT/opt/sayit/skills/sayit/SKILL.md" \
    "$DEB_ROOT/usr/lib/systemd/user/sayit.service" \
    "$DEB_ROOT/usr/lib/systemd/user/sayit-desktop.service" \
    "$DEB_ROOT/usr/share/applications/sayit.desktop" \
    "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps/sayit.png"
  cat > "$DEB_ROOT/DEBIAN/control" <<EOF
Package: sayit
Version: $VERSION
Section: sound
Priority: optional
Architecture: amd64
Maintainer: a1denvalu3
Provides: say-the-rest
Conflicts: say-the-rest
Replaces: say-the-rest
Depends: libgtk-3-0t64 | libgtk-3-0, libwebkit2gtk-4.1-0, libayatana-appindicator3-1, libxdo3
Description: Private local text-to-speech for Linux
 Read selected text aloud with offline models and local voice cloning.
EOF
  dpkg-deb --root-owner-group --build "$DEB_ROOT" \
    "$ROOT_DIR/dist/sayit_${VERSION}_amd64.deb"

  APPDIR="$ROOT_DIR/dist/sayIt.AppDir"
  rm -rf "$APPDIR"
  mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps" "$APPDIR/usr/share/metainfo" "$APPDIR/usr/share/sayit"
  cp -a "$STAGE/runtime" "$APPDIR/usr/bin/"
  cp "$STAGE/sayit" "$STAGE/sayit-service" "$STAGE/sayit-desktop" "$STAGE/sayit-inference-worker" "$APPDIR/usr/bin/"
  mkdir -p "$APPDIR/usr/share/doc/sayit"
  cp "$STAGE/LICENSE" "$STAGE/Apache-2.0.txt" "$STAGE/QWEN-ONNX-NOTICE.txt" "$APPDIR/usr/share/doc/sayit/"
  cp "$STAGE/SONIC-NOTICE.txt" "$STAGE/SONIC-LICENSE.txt" "$APPDIR/usr/share/doc/sayit/"
  cp "$STAGE/PHONON-NOTICE.txt" "$STAGE/PHONON-LICENSE.txt" "$APPDIR/usr/share/doc/sayit/"
  cp "$ROOT_DIR/packaging/linux-appimage/AppRun" "$APPDIR/AppRun"
  cp "$ROOT_DIR/packaging/linux/sayit.desktop" "$APPDIR/usr/share/applications/sayit.desktop"
  cp "$ROOT_DIR/apps/desktop/src-tauri/icons/icon.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/sayit.png"
  cp "$ROOT_DIR/packaging/linux/sayit.metainfo.xml" \
    "$APPDIR/usr/share/metainfo/sh.sayit.desktop.metainfo.xml"
  cp "$ROOT_DIR/packaging/linux-appimage/sayit-appimage.service" "$APPDIR/usr/share/sayit/"
  cp "$ROOT_DIR/packaging/linux-appimage/sayit-appimage-desktop.service" "$APPDIR/usr/share/sayit/"
  cp -a "$STAGE/skills" "$APPDIR/usr/share/sayit/"
  chmod 755 "$APPDIR/AppRun" "$APPDIR/usr/bin/"sayit*
  LINUXDEPLOY="$ROOT_DIR/dist/linuxdeploy-x86_64.AppImage"
  LINUXDEPLOY_SHA256=c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d
  curl --fail --location --retry 3 \
    "https://github.com/linuxdeploy/linuxdeploy/releases/download/1-alpha-20251107-1/linuxdeploy-x86_64.AppImage" \
    --output "$LINUXDEPLOY"
  verify_sha256 "$LINUXDEPLOY_SHA256" "$LINUXDEPLOY"
  chmod +x "$LINUXDEPLOY"
  APPIMAGETOOL="$ROOT_DIR/dist/appimagetool-x86_64.AppImage"
  APPIMAGETOOL_SHA256=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
  curl --fail --location --retry 3 \
    "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage" \
    --output "$APPIMAGETOOL"
  verify_sha256 "$APPIMAGETOOL_SHA256" "$APPIMAGETOOL"
  chmod +x "$APPIMAGETOOL"
  APPIMAGE_OUTPUT="$ROOT_DIR/dist/sayIt-${VERSION}-x86_64.AppImage"
  APPIMAGE_TEMP="$ROOT_DIR/dist/sayIt-${VERSION}-x86_64.new.AppImage"
  rm -f "$APPIMAGE_TEMP"
  # Bundle WebKitGTK helper processes and injected bundle alongside the bundled
  # libwebkit2gtk-4.1.so so the AppImage works on non-Debian distros (e.g. Arch,
  # Fedora) that do not have /usr/lib/x86_64-linux-gnu/webkit2gtk-4.1.
  WEBKIT_DIR=$(python3 - "$APPDIR/usr/bin/sayit-desktop" <<'PY'
import pathlib, re, subprocess, sys

desktop_bin = sys.argv[1]
pattern = re.compile(rb'/usr/(?:lib(?:64)?(?:/[^/\x00]+)?|libexec)/webkit2gtk-4\.1(?=\x00|/)')
candidates = []
ldd_out = subprocess.check_output(['ldd', desktop_bin], text=True)
for line in ldd_out.splitlines():
    if 'libwebkit2gtk-4.1.so' not in line or '=>' not in line:
        continue
    lib_path = pathlib.Path(line.split('=>', 1)[1].strip().split()[0])
    if lib_path.is_file():
        for match in pattern.findall(lib_path.read_bytes()):
            text = match.decode('ascii')
            if text not in candidates:
                candidates.append(text)
for fallback in (
    '/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1',
    '/usr/lib64/webkit2gtk-4.1',
    '/usr/lib/webkit2gtk-4.1',
    '/usr/libexec/webkit2gtk-4.1',
):
    if fallback not in candidates:
        candidates.append(fallback)
for candidate in candidates:
    root = pathlib.Path(candidate)
    if (root / 'WebKitNetworkProcess').is_file() and (root / 'WebKitWebProcess').is_file():
        print(candidate)
        sys.exit(0)
sys.exit('Could not locate webkit2gtk-4.1 helper executables on build host')
PY
)
  WEBKIT_REL="${WEBKIT_DIR#/}"
  WEBKIT_DEST="$APPDIR/$WEBKIT_REL"
  mkdir -p "$WEBKIT_DEST/injected-bundle"
  WEBKIT_DEPLOY_ARGS=()
  WEBKIT_HELPERS=()
  for helper in WebKitNetworkProcess WebKitWebProcess injected-bundle/libwebkit2gtkinjectedbundle.so; do
    if [ ! -f "$WEBKIT_DIR/$helper" ]; then
      echo "Missing required WebKit helper: $WEBKIT_DIR/$helper" >&2
      exit 1
    fi
    cp -L "$WEBKIT_DIR/$helper" "$WEBKIT_DEST/$helper"
    WEBKIT_DEPLOY_ARGS+=(--deploy-deps-only "$WEBKIT_DEST/$helper")
    WEBKIT_HELPERS+=("$WEBKIT_DEST/$helper")
  done
  if [ -f "$WEBKIT_DIR/WebKitGPUProcess" ]; then
    cp -L "$WEBKIT_DIR/WebKitGPUProcess" "$WEBKIT_DEST/WebKitGPUProcess"
    WEBKIT_DEPLOY_ARGS+=(--deploy-deps-only "$WEBKIT_DEST/WebKitGPUProcess")
    WEBKIT_HELPERS+=("$WEBKIT_DEST/WebKitGPUProcess")
  fi
  chmod 755 "$WEBKIT_DEST/WebKitNetworkProcess" "$WEBKIT_DEST/WebKitWebProcess"
  if [ -f "$WEBKIT_DEST/WebKitGPUProcess" ]; then
    chmod 755 "$WEBKIT_DEST/WebKitGPUProcess"
  fi
  APPIMAGE_EXTRACT_AND_RUN=1 \
    "$LINUXDEPLOY" --appdir "$APPDIR" \
      --executable "$APPDIR/usr/bin/sayit-desktop" \
      --executable "$APPDIR/usr/bin/sayit-service" \
      --executable "$APPDIR/usr/bin/sayit-inference-worker" \
      "${WEBKIT_DEPLOY_ARGS[@]}" \
      --desktop-file "$APPDIR/usr/share/applications/sayit.desktop" \
      --icon-file "$APPDIR/usr/share/icons/hicolor/256x256/apps/sayit.png"
  for helper in "${WEBKIT_HELPERS[@]}"; do
    if ! readelf -d "$helper" | grep -Eq '(RPATH|RUNPATH).*\$ORIGIN/'; then
      echo "Bundled WebKit helper is missing an \$ORIGIN RUNPATH/RPATH: $helper" >&2
      exit 1
    fi
  done

  # Rewrite only the compiled-in webkit2gtk-4.1 helper prefix from /usr/... to
  # ././... (identical byte length) so bundled libwebkit2gtk spawns the bundled
  # helpers relative to $APPDIR/usr (set as CWD in AppRun) without altering
  # unrelated /usr paths such as /usr/share or /usr/bin/bwrap.
  python3 - "$APPDIR/usr/lib" "$WEBKIT_DIR" <<'PY'
import os, pathlib, sys

lib_dir = pathlib.Path(sys.argv[1])
old_prefix = sys.argv[2].encode('ascii')
if not old_prefix.startswith(b'/usr/'):
    sys.exit(f'Unexpected WebKit helper directory prefix: {old_prefix!r}')
new_prefix = b'././' + old_prefix[4:]
assert len(old_prefix) == len(new_prefix)

patched_files = 0
total_replacements = 0
for path in sorted(lib_dir.glob('libwebkit2gtk-4.1.so*')):
    if path.is_symlink() or not path.is_file():
        continue
    data = path.read_bytes()
    count = data.count(old_prefix)
    if count == 0:
        continue
    os.chmod(path, path.stat().st_mode | 0o200)
    updated = data.replace(old_prefix, new_prefix)
    assert len(updated) == len(data)
    assert old_prefix not in updated
    path.write_bytes(updated)
    patched_files += 1
    total_replacements += count

if patched_files == 0 or total_replacements == 0:
    sys.exit(f'Failed to patch {old_prefix.decode()} in bundled libwebkit2gtk-4.1')
print(f'Patched {total_replacements} WebKit helper path(s) in {patched_files} file(s)')
PY

  APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 \
    "$APPIMAGETOOL" "$APPDIR" "$APPIMAGE_TEMP"
  mv -f "$APPIMAGE_TEMP" "$APPIMAGE_OUTPUT"
fi
