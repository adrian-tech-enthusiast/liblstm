#include <stdio.h>
#include <allocator.h>
#include <test.h>
#include "test_log.h"
#include "test_memory.h"

/**
 * More rounds than any job here has requests.
 */
#define MOST_ROUNDS 5000

/**
 * Room for the text of a check.
 */
#define TEXT_SIZE 128

/** {@inheritdoc} */
struct allocator_counter *test_memory_counter(void) {
  static struct allocator_counter counter;
  return &counter;
}

/** {@inheritdoc} */
int test_memory_start(void) {
  struct allocator_counter *counter = test_memory_counter();
  if (allocator_counter_start(counter, NULL) != 0) {
    return 1;
  }
  const struct allocator counting_allocator = allocator_counter_functions(counter);
  return allocator_set(&counting_allocator);
}

/** {@inheritdoc} */
size_t test_memory_blocks(const void *context) {
  return allocator_counter_blocks(context);
}

/** {@inheritdoc} */
int test_memory_messages(const char *name, allocator_job_function job, void *context) {
  struct allocator_counter *counter = test_memory_counter();
  if (test_log_start() != 0) {
    return unit_test_report(name, 0, "the messages can be kept");
  }

  // One more request fails in each round, until the job doesn't reach it.
  size_t failed_count = 0;
  size_t wrong_count = 0;
  enum allocator_job_result result = ALLOCATOR_JOB_FAILED;
  while (result == ALLOCATOR_JOB_FAILED && failed_count < MOST_ROUNDS) {
    allocator_counter_fail_once(counter, failed_count + 1);
    result = job(context);
    allocator_counter_fail_none(counter);
    int message_count = test_log_take();
    int expected_count = (result == ALLOCATOR_JOB_FAILED) ? 1 : 0;
    wrong_count += (message_count == expected_count) ? 0 : 1;
    failed_count += (result == ALLOCATOR_JOB_FAILED) ? 1 : 0;
  }
  test_log_stop();
  char text[TEXT_SIZE];
  (void)snprintf(text, sizeof(text), "one message for each of %zu failed requests; wrong: %zu", failed_count, wrong_count);
  return unit_test_report(name, result == ALLOCATOR_JOB_DONE && failed_count > 0 && wrong_count == 0, text);
}
