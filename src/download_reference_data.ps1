$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$refDir = "D:\Karhutla_AI\data\reference"
$meta = Import-Csv "$refDir\provinces_metadata.csv"

# 1. Download NOAA ONI (oni.ascii.txt)
Write-Output "Fetching NOAA ONI..."
$oniUrl = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
$oniResp = Invoke-WebRequest -Uri $oniUrl -UseBasicParsing -TimeoutSec 30
$seasonMap = @{
    "DJF" = 1; "JFM" = 2; "FMA" = 3; "MAM" = 4;
    "AMJ" = 5; "MJJ" = 6; "JJA" = 7; "JAS" = 8;
    "ASO" = 9; "SON" = 10; "OND" = 11; "NDJ" = 12
}
$oniLines = @("year,month,oni")
foreach ($line in ($oniResp.Content -split "`r?`n")) {
    $t = $line.Trim()
    if (-not $t -or $t.StartsWith("SEAS")) { continue }
    $parts = $t -split "\s+"
    if ($parts.Count -lt 4) { continue }
    $seas = $parts[0]
    if (-not $seasonMap.ContainsKey($seas)) { continue }
    $yr = 0
    if (-not [int]::TryParse($parts[1], [ref]$yr)) { continue }
    if ($yr -lt 2011) { continue }
    $anom = $parts[3]
    $oniLines += "$yr,$($seasonMap[$seas]),$anom"
}
$oniPath = "$refDir\oni_monthly.csv"
[System.IO.File]::WriteAllLines($oniPath, $oniLines, $utf8NoBom)
Write-Output ("Saved ONI rows: " + ($oniLines.Count - 1) + " to $oniPath")

# 2. Download Indonesia GeoJSON (try ans-4175 first if it has 34 provinces, else superpikar)
$nameMap = @{
    "ACEH" = "Aceh"
    "DI. ACEH" = "Aceh"
    "NANGGROE ACEH DARUSSALAM" = "Aceh"
    "BALI" = "Bali"
    "BANGKA BELITUNG" = "Bangka-Belitung Islands"
    "KEPULAUAN BANGKA BELITUNG" = "Bangka-Belitung Islands"
    "BANTEN" = "Banten"
    "BENGKULU" = "Bengkulu"
    "JAWA TENGAH" = "Central Java"
    "KALIMANTAN TENGAH" = "Central Kalimantan"
    "SULAWESI TENGAH" = "Central Sulawesi"
    "JAWA TIMUR" = "East Java"
    "KALIMANTAN TIMUR" = "East Kalimantan"
    "NUSA TENGGARA TIMUR" = "East Nusa Tenggara"
    "NUSATENGGARA TIMUR" = "East Nusa Tenggara"
    "GORONTALO" = "Gorontalo"
    "DKI JAKARTA" = "Jakarta Special Capital Region"
    "JAKARTA RAYA" = "Jakarta Special Capital Region"
    "JAMBI" = "Jambi"
    "LAMPUNG" = "Lampung"
    "MALUKU" = "Maluku"
    "KALIMANTAN UTARA" = "North Kalimantan"
    "MALUKU UTARA" = "North Maluku"
    "SULAWESI UTARA" = "North Sulawesi"
    "SUMATERA UTARA" = "North Sumatra"
    "PAPUA" = "Papua"
    "IRIAN JAYA TIMUR" = "Papua"
    "IRIAN JAYA TENGAH" = "Papua"
    "RIAU" = "Riau"
    "KEPULAUAN RIAU" = "Riau Islands"
    "KALIMANTAN SELATAN" = "South Kalimantan"
    "SULAWESI SELATAN" = "South Sulawesi"
    "SUMATERA SELATAN" = "South Sumatra"
    "SULAWESI TENGGARA" = "Southeast Sulawesi"
    "DI YOGYAKARTA" = "Special Region of Yogyakarta"
    "D.I. YOGYAKARTA" = "Special Region of Yogyakarta"
    "DAERAH ISTIMEWA YOGYAKARTA" = "Special Region of Yogyakarta"
    "YOGYAKARTA" = "Special Region of Yogyakarta"
    "JAWA BARAT" = "West Java"
    "KALIMANTAN BARAT" = "West Kalimantan"
    "NUSA TENGGARA BARAT" = "West Nusa Tenggara"
    "NUSATENGGARA BARAT" = "West Nusa Tenggara"
    "PAPUA BARAT" = "West Papua"
    "IRIAN JAYA BARAT" = "West Papua"
    "SULAWESI BARAT" = "West Sulawesi"
    "SUMATERA BARAT" = "West Sumatra"
}

$geoUrls = @(
    "https://raw.githubusercontent.com/ans-4175/peta-indonesia-geojson/master/indonesia-prov.geojson",
    "https://raw.githubusercontent.com/superpikar/indonesia-geojson/master/indonesia-province-simple.json"
)

$bestGeo = $null
$bestMatched = @()
$bestSource = ""

foreach ($gUrl in $geoUrls) {
    try {
        Write-Output "Trying GeoJSON: $gUrl"
        $resp = Invoke-WebRequest -Uri $gUrl -UseBasicParsing -TimeoutSec 45
        $geoObj = $resp.Content | ConvertFrom-Json
        $matched = New-Object System.Collections.Generic.HashSet[string]
        $unmatched = @()
        foreach ($feat in $geoObj.features) {
            $props = $feat.properties
            $rawName = $null
            foreach ($cand in @("Propinsi", "PROVINSI", "provinsi", "name", "NAME_1", "province")) {
                if ($props.PSObject.Properties.Name -contains $cand -and $props.$cand) {
                    $rawName = $props.$cand.ToString().Trim()
                    break
                }
            }
            if ($rawName) {
                $key = $rawName.ToUpper() -replace "\s+", " "
                if ($nameMap.ContainsKey($key)) {
                    $enName = $nameMap[$key]
                    $props | Add-Member -NotePropertyName "province" -NotePropertyValue $enName -Force
                    [void]$matched.Add($enName)
                } else {
                    $unmatched += $rawName
                }
            }
        }
        Write-Output ("Features=" + $geoObj.features.Count + " Matched=" + $matched.Count + " Unmatched=(" + ($unmatched -join "; ") + ")")
        if ($matched.Count -gt $bestMatched.Count) {
            $bestGeo = $geoObj
            $bestMatched = $matched
            $bestSource = $gUrl
        }
        if ($matched.Count -eq 34) { break }
    } catch {
        Write-Output ("Failed fetching ${gUrl}: " + $_.Exception.Message)
    }
}

if (-not $bestGeo) { throw "Could not download any GeoJSON!" }

$expected = $meta | Select-Object -ExpandProperty province
$missing = $expected | Where-Object { -not $bestMatched.Contains($_) }
Write-Output ("Chosen GeoJSON: $bestSource (matched $($bestMatched.Count)/34)")
if ($missing.Count -gt 0) {
    Write-Output ("Missing provinces: " + ($missing -join ", "))
}

$geoPath = "$refDir\indonesia_provinces.geojson"
$geoJsonOut = $bestGeo | ConvertTo-Json -Depth 20 -Compress
[System.IO.File]::WriteAllText($geoPath, $geoJsonOut, $utf8NoBom)
Write-Output "Saved GeoJSON to $geoPath"
