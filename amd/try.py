"""Does the Radeon take work? One queue, 16 MB filled and read back. try.py DIRECTORY-OF-THE-ROCM-LIBRARIES"""
import ctypes as C
import sys

hip = C.CDLL(sys.argv[1] + "/libamdhip64.so.7")


def ok(what, err):
    if err:
        sys.exit(f"The Radeon cannot {what} (HIP error {err}).")


queue, mem, back = C.c_void_p(), C.c_void_p(), (C.c_ubyte * 16)()
ok("be found", hip.hipInit(0))
ok("open a work queue", hip.hipStreamCreateWithFlags(C.byref(queue), 1))
err = hip.hipMalloc(C.byref(mem), C.c_size_t(1 << 24))
if err == 2:  # full to the brim: somebody else has it all, and the queue above did open
    print("The Radeon works, but its memory is full. Close what else is using it.")
    sys.exit(3)
ok("give memory", err)
ok("fill memory", hip.hipMemset(mem, 7, C.c_size_t(1 << 24)))
ok("hand it back", hip.hipMemcpy(back, mem, C.c_size_t(16), 2))
if bytes(back) != b"\7" * 16:
    sys.exit("The Radeon calculates wrongly.")
