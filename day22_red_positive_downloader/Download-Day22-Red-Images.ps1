$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$csvPath = Join-Path $here 'SOURCES.csv'
$outDir = Join-Path $here 'day22_red_positive_downloads'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$sources = Import-Csv -LiteralPath $csvPath
$results = @()

Add-Type -AssemblyName System.Net.Http
$handler = New-Object System.Net.Http.HttpClientHandler
$client = New-Object System.Net.Http.HttpClient($handler)
$client.Timeout = [TimeSpan]::FromSeconds(45)
$client.DefaultRequestHeaders.UserAgent.ParseAdd('Mozilla/5.0 (Windows NT 10.0; Win64; x64) Day22-F1FlagDetection/1.0')

try {
    foreach ($item in $sources) {
        $name = $item.FilenameBase
        Write-Host "Downloading $name ..." -ForegroundColor Cyan
        try {
            $response = $client.GetAsync($item.DirectImageURL).GetAwaiter().GetResult()
            if (-not $response.IsSuccessStatusCode) {
                throw "HTTP $([int]$response.StatusCode) $($response.ReasonPhrase)"
            }
            $mediaType = $response.Content.Headers.ContentType.MediaType
            if (-not $mediaType -or -not $mediaType.StartsWith('image/')) {
                throw "Response was not an image (Content-Type: $mediaType)"
            }
            switch ($mediaType.ToLowerInvariant()) {
                'image/jpeg' { $extension = '.jpg' }
                'image/jpg'  { $extension = '.jpg' }
                'image/png'  { $extension = '.png' }
                'image/webp' { $extension = '.webp' }
                'image/avif' { $extension = '.avif' }
                default      { $extension = '.img' }
            }
            $bytes = $response.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult()
            if ($bytes.Length -lt 10000) { throw "Image response unusually small ($($bytes.Length) bytes)" }
            $path = Join-Path $outDir ($name + $extension)
            [System.IO.File]::WriteAllBytes($path, $bytes)
            $results += [pscustomobject]@{
                Filename = (Split-Path -Leaf $path)
                Status = 'Downloaded - inspect visually before annotation'
                Bytes = $bytes.Length
                LicenseStatus = $item.LicenseStatus
                SourcePage = $item.SourcePage
            }
            Write-Host "  OK: $([math]::Round($bytes.Length / 1KB, 1)) KB ($mediaType)" -ForegroundColor Green
        }
        catch {
            $results += [pscustomobject]@{
                Filename = $name
                Status = "FAILED: $($_.Exception.Message)"
                Bytes = 0
                LicenseStatus = $item.LicenseStatus
                SourcePage = $item.SourcePage
            }
            Write-Warning "Could not download $name : $($_.Exception.Message)"
        }
    }
}
finally {
    $client.Dispose()
}

$report = Join-Path $outDir 'DOWNLOAD_REPORT.csv'
$results | Export-Csv -LiteralPath $report -NoTypeInformation -Encoding UTF8
$ok = @($results | Where-Object { $_.Bytes -gt 0 }).Count
$failed = $results.Count - $ok
Write-Host "`nFinished: $ok downloaded, $failed failed." -ForegroundColor Yellow
Write-Host "Download folder: $outDir"
Write-Host "Report: $report"
Write-Host 'These are candidate photos: inspect all files for exact flag visibility, near-duplicates and resolution before annotating.'
