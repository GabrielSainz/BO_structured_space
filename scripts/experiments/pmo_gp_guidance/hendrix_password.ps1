param([switch]$Save, [switch]$ReadForSsh)

$ErrorActionPreference = 'Stop'
$directory = Join-Path $env:LOCALAPPDATA 'ROTLSC'
$credential = Join-Path $directory 'hendrix.password.dpapi'

if ($Save) {
    $password = Read-Host 'Hendrix password' -AsSecureString
    try {
        if ($password.Length -eq 0) { throw 'Enter a nonempty password.' }
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
        $password | ConvertFrom-SecureString | Set-Content -LiteralPath $credential -Encoding Ascii
    }
    finally {
        $password.Dispose()
    }
    Write-Output "Saved encrypted Hendrix password to $credential"
    return
}

if (-not $ReadForSsh -or -not $env:PMO_EXPECTED_PASSWORD_PROMPT) {
    throw 'Run this script with -Save to set the Hendrix password.'
}

$password = Get-Content -Raw -LiteralPath $credential | ForEach-Object {
    ConvertTo-SecureString -String $_.Trim()
}
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $buffer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($password)
    try {
        [Console]::Write([Runtime.InteropServices.Marshal]::PtrToStringBSTR($buffer))
        [Console]::Write("`n")
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($buffer)
    }
}
finally {
    $password.Dispose()
}
