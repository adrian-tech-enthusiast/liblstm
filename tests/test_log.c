/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file test_log.c
 * @brief The messages of the library, kept for a test: a refusal has to log one, with the right
 *   reason.
 */

#include <stdio.h>
#include <string.h>
#include <logger_recorder.h>
#include <strutils.h>
#include <test.h>
#include "test_log.h"

/**
 * What stands in front of the reason in each message of the library.
 */
#define MESSAGE_START "ERROR lstm: "

/**
 * How a message ends whose text was cut.
 */
#define CUT_END " [cut off]\n"

/**
 * More rounds than any job here has requests.
 */
#define MOST_ROUNDS 5000

/**
 * The messages. The recorder has to stay in its place while it runs.
 */
static struct logger_recorder recorder;

/** {@inheritdoc} */
int test_log_start(void) {
  return logger_recorder_start(&recorder);
}

/**
 * Tell whether there is exactly one message.
 *
 * @param const char *messages
 *   The messages, each one with its line feed.
 *
 * @return int
 *   1 when there is one; otherwise 0.
 */
static int is_one_message(const char *messages) {
  const char *line_end = strchr(messages, '\n');
  return line_end != NULL && line_end[1] == '\0';
}

/**
 * Check that a call was refused with one message, and how that begins.
 *
 * @param int was_refused
 *   1 when the call reported the refusal; otherwise 0.
 * @param const char *messages
 *   The messages since the last check.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   1 when it was; otherwise 0, and the messages are printed.
 */
static int is_refusal(int was_refused, const char *messages, const char *reason) {
  const char *text = st_text_after(messages, MESSAGE_START);
  int has_reason = (st_text_after(text, reason) != NULL);
  if (was_refused == 1 && is_one_message(messages) && has_reason != 0) {
    return 1;
  }
  printf("  refused: %d; the messages: %s\n", was_refused, messages);
  return 0;
}

/** {@inheritdoc} */
int test_log_expect(const char *name, int was_refused, const char *reason) {
  const char *messages = logger_recorder_take(&recorder);
  int has_passed = is_refusal(was_refused, messages, reason);
  return unit_test_report("it is refused, and says why", has_passed, name);
}

/** {@inheritdoc} */
int test_log_expect_cut(const char *name, int was_refused, const char *reason) {
  const char *messages = logger_recorder_take(&recorder);
  int has_passed = is_refusal(was_refused, messages, reason);
  int is_cut = (strstr(messages, CUT_END) != NULL);
  return unit_test_report("it is refused, and says that the reason is cut", has_passed != 0 && is_cut != 0, name);
}

/** {@inheritdoc} */
int test_log_take_one(void) {
  const char *messages = logger_recorder_take(&recorder);
  return is_one_message(messages);
}

/** {@inheritdoc} */
void test_log_stop(void) {
  (void)logger_recorder_stop(&recorder); // It is refused only when the recorder doesn't run.
}

/**
 * A job whose messages are looked at too.
 */
struct logged_job {

  /**
   * The job.
   *
   * @var allocator_job_function run.
   */
  allocator_job_function run;

  /**
   * What the job gets.
   *
   * @var void *context.
   */
  void *context;
};

/**
 * Run a job, and look whether it logs one message when its memory is missing, and none when it
 * works.
 *
 * @param void *context
 *   The job, a struct logged_job.
 *
 * @return enum allocator_job_result
 *   How the job ended; ALLOCATOR_JOB_WRONG when there were other messages.
 */
static enum allocator_job_result run_logged_job(void *context) {
  const struct logged_job *job = context;
  enum allocator_job_result result = job->run(job->context);
  const char *messages = logger_recorder_take(&recorder);
  int is_right = (result == ALLOCATOR_JOB_FAILED) ? is_one_message(messages) : messages[0] == '\0';
  return (is_right != 0) ? result : ALLOCATOR_JOB_WRONG;
}

/** {@inheritdoc} */
int test_log_expect_each_time(const char *name, allocator_job_function job, void *context) {
  if (test_log_start() != 0) {
    return unit_test_report(name, 0, "the messages can be kept");
  }
  struct allocator_counter *counter = allocator_counter_of_program();
  struct logged_job logged = {.run = job, .context = context};
  const struct allocator_counter_job counted_job = {.run = run_logged_job, .context = &logged, .request_count = 0, .most_rounds = MOST_ROUNDS};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  test_log_stop();
  return unit_test_report(name, is_right, text);
}
