#!/bin/sh

set -eu

TRINO_CLI_VERSION="${TRINO_CLI_VERSION:-484}"
TRINO_CLI_SHA256_484="9a4dc15cf68af58e05165cbf0b5de20fbeb8af0f5280cb43568ac9001aef9b4e"

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_root=$(dirname -- "$script_dir")
install_dir="$project_root/.tools"
destination="$install_dir/trino"
download_url="https://github.com/trinodb/trino/releases/download/$TRINO_CLI_VERSION/trino-cli-$TRINO_CLI_VERSION"

if ! command -v java >/dev/null 2>&1; then
    echo "Java 11 or newer is required to run the Trino CLI." >&2
    exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to download the Trino CLI." >&2
    exit 1
fi

mkdir -p "$install_dir"
temporary=$(mktemp "$install_dir/trino.tmp.XXXXXX")
trap 'rm -f "$temporary"' EXIT HUP INT TERM

echo "Downloading Trino CLI $TRINO_CLI_VERSION..."
curl --fail --location --retry 3 --output "$temporary" "$download_url"

if [ "$TRINO_CLI_VERSION" = "484" ]; then
    actual_sha256=$(sha256sum "$temporary" | awk '{print $1}')
    if [ "$actual_sha256" != "$TRINO_CLI_SHA256_484" ]; then
        echo "Trino CLI checksum verification failed." >&2
        exit 1
    fi
else
    echo "Warning: no pinned checksum is configured for Trino CLI $TRINO_CLI_VERSION." >&2
fi

chmod 0755 "$temporary"
mv -f "$temporary" "$destination"
trap - EXIT HUP INT TERM

"$destination" --version
echo "Installed at $destination"
