/* Start does not clear instructions already counted, so the child
 * must be launched with --instr-at-start=no.
 */

#include <valgrind/cachegrind.h>

void asv_numpy_cachegrind_start(void)
{
    CACHEGRIND_START_INSTRUMENTATION;
}

void asv_numpy_cachegrind_stop(void)
{
    CACHEGRIND_STOP_INSTRUMENTATION;
}
