/**
 * @file test_log.c
 * @brief The messages of the library, kept for a test: a refusal has to log one, with the right reason.
 */

#include <stdio.h>
#include <string.h>
#include <logger.h>
#include <test.h>
#include "test_log.h"

/**
 * Room for the text of one message.
 */
#define TEXT_SIZE 256

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 128

/**
 * More rounds than any job here has requests for memory.
 */
#define MOST_ROUNDS 5000

/**
 * What came since the last check.
 */
struct kept_messages {

  /**
   * How many messages came.
   *
   * @var int count.
   */
  int count;

  /**
   * The text of the last one.
   *
   * @var char text[TEXT_SIZE].
   */
  char text[TEXT_SIZE];
};

/**
 * The messages of the running test.
 */
static struct kept_messages kept;

/**
 * Keep one message.
 *
 * @param const struct logger_message *message
 *   The message.
 * @param void *context
 *   Where it is kept.
 *
 * @return int
 *   Always 0.
 */
static int keep_message(const struct logger_message *message, void *context) {
  struct kept_messages *messages = context;
  messages->count++;
  (void)snprintf(messages->text, sizeof(messages->text), "%s", message->text);
  return 0;
}

/**
 * The destination that keeps them.
 */
static const struct logger_destination destination = {.write_message = keep_message, .context = &kept, .lowest_level = LOGGER_ERROR};

/** {@inheritdoc} */
int test_log_start(void) {
  kept.count = 0;
  kept.text[0] = '\0';
  return logger_add_destination(&destination);
}

/** {@inheritdoc} */
int test_log_expect(const char *name, int was_refused, const char *reason) {
  size_t length = strlen(reason);
  int is_same = strncmp(kept.text, reason, length) == 0;
  int has_passed = was_refused == 1 && kept.count == 1 && is_same != 0;
  if (has_passed == 0) {
    printf("  refused: %d; messages: %d; the last one: %s\n", was_refused, kept.count, kept.text);
  }
  kept.count = 0;
  kept.text[0] = '\0';
  return unit_test_report("it is refused, and says why", has_passed, name);
}

/** {@inheritdoc} */
int test_log_take(void) {
  int count = kept.count;
  kept.count = 0;
  kept.text[0] = '\0';
  return count;
}

/** {@inheritdoc} */
void test_log_stop(void) {
  (void)logger_remove_destination(&destination);
}

/** {@inheritdoc} */
int test_log_expect_each_time(const char *name, allocator_job_function job, void *context) {
  struct allocator_counter *counter = allocator_counter_of_program();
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
  char text[NAME_SIZE];
  (void)snprintf(text, sizeof(text), "one message for each of %zu failed requests; wrong: %zu", failed_count, wrong_count);
  return unit_test_report(name, result == ALLOCATOR_JOB_DONE && failed_count > 0 && wrong_count == 0, text);
}
