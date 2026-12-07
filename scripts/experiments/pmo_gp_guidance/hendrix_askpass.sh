#!/usr/bin/env bash

# SSH passes the prompt as one argument. Ignore other prompts, including host keys.
[[ ${SSH_ASKPASS_PROMPT:-} != confirm ]] || exit 1
[[ -n ${PMO_EXPECTED_PASSWORD_PROMPT:-} ]] || exit 1
case "${1% }" in
    "$PMO_EXPECTED_PASSWORD_PROMPT"|"Password:"|"password:") ;;
    *) exit 1 ;;
esac
script_dir=$(cd -- "$(dirname -- "$0")" && pwd) || exit 1
exec powershell.exe -NoProfile -NonInteractive -File "$(cygpath -aw "$script_dir/hendrix_password.ps1")" -ReadForSsh
