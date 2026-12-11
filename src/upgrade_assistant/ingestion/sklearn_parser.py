import re
from dataclasses import dataclass    # defines a class  stores data



_VERSION_RE = re.compile(r"^Version (\d+\.\d+\.\d+)\s*$")
_MONTH_RE = re.compile(r"^\*\*([A-Z][a-z]+ \d{4})\*\*\s*$")
_UNDERLINE_RE = re.compile(r"^([=\-.~^])\1{2,}\s*$")


# defining the srtucture for storing one release info
@dataclass
class ReleaseBlock:
    version :str
    released_month: str | None
    lines : list[str]
    

# accepts document as string and return list of rb
def split_releases(text:str)-> list[ReleaseBlock]:

    
    blocks : list[ReleaseBlock]=[]
    current : ReleaseBlock | None=None
    
    for line in text.splitlines():
        m  = _VERSION_RE.match(line)
        if m:
            current = ReleaseBlock(
                version = m.group(1),
                released_month = None,
                lines = []
            )
            blocks .append(current)
            continue
        if current is None:
            continue
        
        if current.released_month is None and len(current.lines)<6:
            d=_MONTH_RE.match(line)
            if d:
                current.released_month=d.group(1)
        current.lines.append(line)
    return blocks   

@dataclass
class RawEntry:
    version : str
    released_month : str | None
    section : str | None
    lines : list[str]
    
    @property    
    def raw_text(self)->str:
        return "\n".join(self.lines)          # converts the list of lines to on string ,line breaks
    
def _make(block: ReleaseBlock,section: str | None,lines: list[str]) -> RawEntry:
    while lines and not lines[-1].strip():
        lines.pop()  # drops blank lines
    return RawEntry(block.version,block.released_month,section,lines)
        
        
def split_entries(block:ReleaseBlock)-> list[RawEntry]:
    entries : list[RawEntry]=[]
    section : str| None = None
    cur : list[str] | None=None  # collect lines from current entry
    cur_section : str |None=None # remembers which section the current entry belongs to
    lines = block.lines
    
    for i, line in enumerate(lines):
        nxt = lines[i+1]if i+1 < len(lines) else ""
        
        is_indented = line.startswith((" ","\t"))
        is_blank = not line.strip()
        
        if cur is not None and (is_indented or is_blank):
            cur.append(line)
            continue
        
        if cur is not None:
            entries.append(_make(block,cur_section,cur))
            cur = None
            
        if line.startswith("- "):
           cur = [line]
           cur_section = section
        elif line.strip()and _UNDERLINE_RE.match(nxt.strip()):
            section = line.strip()
        
        
    if cur is not None:
        entries.append(_make(block,cur_section,cur))
    return entries