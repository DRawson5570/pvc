import sys
p=sys.argv[1]+'/src/llama-context.cpp'
s=open(p).read()
anchor="""        pvc_clear();
        return -1;
    };
"""
assert s.count(anchor)==1
inj="""    // TEST-ONLY FAULT INJECTION (throwaway build, never shipped): the first capture
    // at a non-zero page offset reports that the page store could not be allocated.
    { static int injected = 0; if (nc > 0 && pvc_offset > 0 && injected++ == 0) { return alloc_failed(0, total_n); } }
"""
s=s.replace(anchor, anchor+inj)
open(p,'w').write(s)
print("injected", p)
