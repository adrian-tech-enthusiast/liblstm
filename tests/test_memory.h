#ifndef TEST_MEMORY_H
#define TEST_MEMORY_H

#include <stddef.h>
#include <allocator_counter.h>

/**
 * Put a counter before malloc(), so that the tests see each request for memory and each block that is
 * left. Call it once, before the first request.
 *
 * @return int
 *   0 on success; otherwise 1.
 */
int test_memory_start(void);

/**
 * Give the counter.
 *
 * @return struct allocator_counter*
 *   The counter, which stays as long as the program.
 */
struct allocator_counter *test_memory_counter(void);

/**
 * Count the blocks in use, for unit_test_run_groups().
 *
 * @param const void *context
 *   The counter.
 *
 * @return size_t
 *   The number of blocks.
 */
size_t test_memory_blocks(const void *context);

/**
 * Let each request of a job fail in turn, and check that the library logs one message each time, no more
 * and no less.
 *
 * @param const char *name
 *   What the job does, for the pass or fail line.
 * @param allocator_job_function job
 *   The job. It stops at the first failure, and every request is one of the library.
 * @param void *context
 *   What the job gets.
 *
 * @return int
 *   0 when each failure has its message; otherwise 1.
 */
int test_memory_messages(const char *name, allocator_job_function job, void *context);

#endif // TEST_MEMORY_H
