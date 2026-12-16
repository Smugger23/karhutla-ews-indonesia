$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$meta = Import-Csv "D:\Karhutla_AI\data\reference\provinces_metadata.csv"
$outPath = "D:\Karhutla_AI\data\raw\weather_daily_provinces.csv"

$existingCounts = @{}
if (Test-Path $outPath) {
    Get-Content $outPath | Select-Object -Skip 1 | ForEach-Object {
        $p = ($_ -split ',')[1]
        if ($p) {
            if (-not $existingCounts.ContainsKey($p)) { $existingCounts[$p] = 0 }
            $existingCounts[$p]++
        }
    }
    $sw = [System.IO.StreamWriter]::new($outPath, $true, $utf8NoBom)
} else {
    $sw = [System.IO.StreamWriter]::new($outPath, $false, $utf8NoBom)
    $sw.WriteLine("date,province,precipitation_sum,temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_max")
}

$totalRows = 0
$idx = 0
foreach ($row in $meta) {
    $idx++
    $prov = $row.province
    if ($existingCounts.ContainsKey($prov) -and $existingCounts[$prov] -ge 5423) {
        Write-Output "[$idx/34] $prov : already downloaded ($($existingCounts[$prov]) days), skipping"
        continue
    }

    $lat = $row.lat
    $lon = $row.lon
    $url = "https://archive-api.open-meteo.com/v1/archive?latitude=$lat&longitude=$lon&start_date=2012-01-01&end_date=2026-11-05&daily=precipitation_sum,temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_max&timezone=Asia%2FJakarta"

    $data = $null
    $delays = @(15, 30, 60)
    for ($attempt = 0; $attempt -le 3; $attempt++) {
        try {
            $resp = Invoke-RestMethod -Uri $url -Method Get -TimeoutSec 60
            $data = $resp
            break
        } catch {
            if ($attempt -lt 3) {
                $waitSec = $delays[$attempt]
                Write-Output "Retry $($attempt + 1) for $prov after ${waitSec}s: $($_.Exception.Message)"
                Start-Sleep -Seconds $waitSec
            } else {
                $sw.Close()
                throw "Failed fetching weather for $prov after 3 retries: $($_.Exception.Message)"
            }
        }
    }

    $dates = $data.daily.time
    $precip = $data.daily.precipitation_sum
    $tmax = $data.daily.temperature_2m_max
    $rh = $data.daily.relative_humidity_2m_mean
    $wind = $data.daily.wind_speed_10m_max

    for ($i = 0; $i -lt $dates.Count; $i++) {
        $pVal = if ($null -eq $precip[$i]) { "" } else { $precip[$i].ToString([System.Globalization.CultureInfo]::InvariantCulture) }
        $tVal = if ($null -eq $tmax[$i]) { "" } else { $tmax[$i].ToString([System.Globalization.CultureInfo]::InvariantCulture) }
        $rVal = if ($null -eq $rh[$i]) { "" } else { $rh[$i].ToString([System.Globalization.CultureInfo]::InvariantCulture) }
        $wVal = if ($null -eq $wind[$i]) { "" } else { $wind[$i].ToString([System.Globalization.CultureInfo]::InvariantCulture) }
        $sw.WriteLine("$($dates[$i]),$prov,$pVal,$tVal,$rVal,$wVal")
        $totalRows++
    }
    $sw.Flush()
    Write-Output "[$idx/34] $prov : $($dates.Count) days"
    Start-Sleep -Milliseconds 500
}

$sw.Close()
Write-Output "DONE: Appended $totalRows rows to $outPath"
