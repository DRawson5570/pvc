"""TEST-ONLY: make every content capture into the page report an allocation failure when PVC_TEST_FAIL_CAPTURE=1.
Applied to a throwaway copy of the source; the binary is never shipped."""
import sys
p = sys.argv[1] + '/src/llama-context.cpp'
s = open(p).read()
anchor = """        pvc_clear();
        return -1;
    };
"""
assert s.count(anchor) == 1
inj = """    // TEST-ONLY FAULT INJECTION (throwaway build, never shipped)
    { static const bool fail_all = getenv("PVC_TEST_FAIL_CAPTURE") != nullptr; if (fail_all && nc > 0) { return alloc_failed(0, total_n); } }
"""
s = s.replace(anchor, anchor + inj)
open(p, 'w').write(s)
print("injected", p)
