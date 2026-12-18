$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 23: CUB (CCCL 3.7) correctness sweep - clean (18 Dec 2026)

Entered CUB (``src/e35/cub_sweep.cu``, built against the CCCL 3.7 source clone, CUB_VERSION 300700). Checked core device primitives against exact integer invariants at awkward sizes (1, 2, tile boundaries 31/32/33, 1023/1024/1025, 2047/2048, 4096, 65535/65536, 1e5, 1e6):
* DeviceReduce::Sum of ones == n; DeviceScan::ExclusiveSum of ones == 0..n-1; DeviceRadixSort::SortKeys of a descending array == ascending; DeviceSegmentedReduce::Sum with empty and non-empty segments == segment sizes.

All pass (fails=0). Not covered (out of reach / low yield on 8 GB sm_86): num_items > 2^31, exotic key/op/type combinations, decoupled-look-back stress. Core CUB is clean here.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 23: CUB (CCCL 3.7) core primitives correctness sweep - all clean

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
