// Main rows have position base+i. Only the final 1..3 rows diverge;
// locate the first one without adding a separate per-dispatch buffer.
uint fork_start(uint pos,uint last) {
    if(last>=4 && w[pos+last-2]!=w[pos]+last-2) return last-2;
    if(last>=3 && w[pos+last-1]!=w[pos]+last-1) return last-1;
    return last;
}
