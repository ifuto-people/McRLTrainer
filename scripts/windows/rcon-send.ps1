# Minimal RCON client (Source RCON protocol) — local only.
param(
    [string]$Host_ = "127.0.0.1",
    [int]$Port = 25575,
    [string]$Password = "envmod",
    [Parameter(Mandatory=$true)][string]$Command
)
function Read-Packet($stream) {
    $lenBytes = New-Object byte[] 4
    $read = 0
    while ($read -lt 4) { $n = $stream.Read($lenBytes, $read, 4 - $read); if ($n -le 0) { return $null }; $read += $n }
    $len = [BitConverter]::ToInt32($lenBytes, 0)
    $body = New-Object byte[] $len
    $read = 0
    while ($read -lt $len) { $n = $stream.Read($body, $read, $len - $read); if ($n -le 0) { return $null }; $read += $n }
    $id = [BitConverter]::ToInt32($body, 0)
    $type = [BitConverter]::ToInt32($body, 4)
    $text = [System.Text.Encoding]::ASCII.GetString($body, 8, [Math]::Max(0, $len - 10))
    return @{ id = $id; type = $type; body = $text }
}
function Send-Packet($stream, $id, $type, $body) {
    $payload = [System.Text.Encoding]::ASCII.GetBytes($body)
    $size = 4 + 4 + $payload.Length + 2
    $ms = New-Object System.IO.MemoryStream
    $bw = New-Object System.IO.BinaryWriter($ms)
    $bw.Write([Int32]$size); $bw.Write([Int32]$id); $bw.Write([Int32]$type)
    $bw.Write($payload); $bw.Write([Byte]0); $bw.Write([Byte]0)
    $bw.Flush()
    $stream.Write($ms.ToArray(), 0, $ms.Length)
}
$client = New-Object System.Net.Sockets.TcpClient($Host_, $Port)
$stream = $client.GetStream()
Send-Packet $stream 1 3 $Password
$auth = Read-Packet $stream
if ($auth.id -eq -1) { Write-Host "RCON auth failed"; $client.Close(); exit 1 }
Send-Packet $stream 2 2 $Command
$resp = Read-Packet $stream
if ($resp) { Write-Host $resp.body }
$client.Close()
