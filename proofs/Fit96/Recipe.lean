import Fit96.Model
/-!
# The shipped fit96 recipe fits

Constants are copied from the Python planner (fit96/planner.py + fit96/data/dsv41-flash-1214.json);
\`tests/test_lean_constants.py\` re-derives each one from the planner and fails if any differs.
The Engram tables (196,613,849,600 params) are mmap'd from SSD and are not resident, exactly as
in the planner, so they are not in the list.
-/

namespace Fit96.Recipe

-- parameter counts (from the safetensors headers)
def routedExpertsKept : Nat := 271790899200   -- 40 layers x 192 kept experts x 3 x 2304 x 5120
def attention       : Nat := 5064622080
def sharedExperts   : Nat := 1415577600
def tokenEmbd       : Nat := 661913600
def output          : Nat := 661913600
def engramProj      : Nat := 314654720
def router          : Nat := 78673920
def attentionAux    : Nat := 61868544
def smallF32        : Nat := 39812720

-- bits per weight in sixteenths (llama.cpp block sizes)
def iq2_xxs : Nat := 33
def q6_k    : Nat := 105
def q8_0    : Nat := 136
def f32     : Nat := 512

def groups : List Group :=
  [ (routedExpertsKept, iq2_xxs), (attention, q8_0), (sharedExperts, q8_0), (tokenEmbd, q8_0),
    (output, q6_k), (engramProj, q8_0), (router, f32), (attentionAux, q8_0), (smallF32, f32) ]

-- KV cache at the stated context (f16), from the reference model.py:
-- per token (3 * 1/2 + 1) * (512 + 128) * 2 bytes = 3200; plus 40 sliding windows of 128 x 512 x 2.
def ctx            : Nat := 131072
def kvBytesPerToken : Nat := 3200
def kvWindowBytes  : Nat := 5242880
def kvBytes        : Nat := kvBytesPerToken * ctx + kvWindowBytes

-- overheads (planner defaults)
def computeBufferBytes : Nat := 4000000000
def engramHotBytes     : Nat := 2000000000
def osReserveBytes     : Nat := 8000000000

def fixedBytes : Nat := kvBytes + computeBufferBytes + engramHotBytes

def GiB : Nat := 1073741824

/-- The shipped recipe is resident in at most 96 GiB. -/
theorem fits_96GiB : residentUnits groups fixedBytes ≤ 128 * (96 * GiB) := by decide

/-- Stronger: it fits in 96 GB (10^9) minus the 8 GB OS reserve, the planner's "usable" budget. -/
theorem fits_usable : residentUnits groups fixedBytes ≤ 128 * (96000000000 - osReserveBytes) := by decide

/-- Exact resident size in units of 1/128 byte (85,501,238,368 bytes exactly). -/
theorem resident_exact : residentUnits groups fixedBytes = 10944158511104 := by decide

/-- Keeping all 384 experts at the same bits does NOT fit in 96 GiB (so pruning is needed). -/
theorem unpruned_does_not_fit :
    ¬ residentUnits ((2 * routedExpertsKept, iq2_xxs) :: groups.tail) fixedBytes ≤ 128 * (96 * GiB) := by
  decide

/-- Any recipe that lowers bits of any group of the shipped one also fits. -/
theorem lower_bits_still_fit {xs : List Group} (h : LowerBits xs groups) :
    residentUnits xs fixedBytes ≤ 128 * (96 * GiB) :=
  fits_of_lower h _ _ fits_96GiB

end Fit96.Recipe
