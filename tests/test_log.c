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
  int has_passed = was_refused == 1 && kept.count == 1 && is_same;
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
