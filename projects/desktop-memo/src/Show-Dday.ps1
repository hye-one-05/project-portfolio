function DOne($eventName,$eventDate,[datetime]$today=(Get-Date).Date){if(!$eventDate){return ''};try{$dateValue=[datetime]$eventDate;$n=($dateValue.Date-$today.Date).Days;$d=if($n-gt 0){"D-$n"}elseif($n-eq 0){'D-Day'}else{'D+'+[math]::Abs($n)};$name=if($eventName){$eventName}else{'디데이'};$name+"`n"+$dateValue.ToString('yyyy.MM.dd')+' | '+$d}catch{''}}
function New-Dday($title='',$date='') {[pscustomobject]@{id=[guid]::NewGuid().ToString();title=[string]$title;date=[string]$date}}
function Read-Ddays($memo) {
  # An explicit empty collection must stay empty instead of reviving old fields.
  if($memo.PSObject.Properties['ddays']){$entries=@($memo.ddays)}
  else {
    $firstTitle=if($memo.event){$memo.event}else{$memo.ddayTitle}
    $firstDate=if($memo.date){$memo.date}else{$memo.ddayDate}
    $entries=@(foreach($pair in @(@($firstTitle,$firstDate),@($memo.event2,$memo.date2),@($memo.event3,$memo.date3))){
      if($pair[0] -or $pair[1]){New-Dday $pair[0] $pair[1]}
    })
  }
  $seen=@{}
  foreach($entry in $entries){
    if($null -eq $entry){continue}
    $entryId=[string]$entry.id
    if(-not $entryId -or $seen.ContainsKey($entryId)){$entryId=[guid]::NewGuid().ToString()}
    $seen[$entryId]=$true
    [pscustomobject]@{id=$entryId;title=[string]$entry.title;date=[string]$entry.date}
  }
}
function D($m,[datetime]$today=(Get-Date).Date){(@(foreach($entry in $m.ddays){DOne $entry.title $entry.date $today})|Where-Object{$_})-join' · '}

$examplePath = Join-Path (Split-Path $PSScriptRoot -Parent) 'examples/memos.json'
$sample = Get-Content -Raw -Encoding UTF8 -LiteralPath $examplePath | ConvertFrom-Json
$referenceDay = [datetime]::ParseExact($sample.today, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
foreach ($record in $sample.memos) {
    foreach ($entry in @(Read-Ddays $record)) {
        DOne $entry.title $entry.date $referenceDay
    }
}
