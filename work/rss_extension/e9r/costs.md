# Radio traffic and opportunities to read

E9 used a cap of 4. E9R sums four budget settings for the same 64 starts within its own cohort. The original and revised cohorts use different seeds. Compare per-shift rates. The denominator for exhaustion counts sender-shifts, including senders that never broadcast. One logical message means one query or one broadcast irrespective of recipient count.

| Study | Schedule | Shifts | Broadcasts | Queries | Messages / shift | Both releases spent | Potential admissions | Addressed nonblank reads |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E9 | fixed | 64 | 512 | 0 | 8.00 | 256/256 | 776 | 174 |
| E9 | late | 64 | 512 | 0 | 8.00 | 256/256 | 781 | 115 |
| E9 | pull | 64 | 485 | 657 | 17.84 | 232/256 | 766 | 185 |
| E9 | trigger | 64 | 511 | 0 | 7.98 | 255/256 | 782 | 190 |
| E9R | fixed | 256 | 2048 | 0 | 8.00 | 1024/1024 | 3081 | 808 |
| E9R | late | 256 | 2048 | 0 | 8.00 | 1024/1024 | 3053 | 578 |
| E9R | pull | 256 | 1968 | 2696 | 18.22 | 946/1024 | 3083 | 876 |
| E9R | trigger | 256 | 2040 | 0 | 7.97 | 1016/1024 | 3029 | 879 |
| E9R | early | 256 | 2048 | 0 | 8.00 | 1024/1024 | 3036 | 819 |

A receiver can qualify in a silent slot. It can also qualify when every transmitted symbol is blank or addressed elsewhere. For this reason the original admission count is unsuitable as a measure of received messages. Here the final column counts admitted receiver-slots with one or more nonblank symbols addressed to that receiver. This clarification does not change any service outcomes.
