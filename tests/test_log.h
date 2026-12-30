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
 * @file test_log.h
 * @brief The messages of the library, kept for a test: a refusal has to log one, with the right
 *   reason.
 */

#ifndef TEST_LOG_H
#define TEST_LOG_H

#include <allocator_counter.h>

/**
 * Start to keep the messages that the library logs.
 *
 * @return int
 *   0 on success; otherwise 1.
 */
int test_log_start(void);

/**
 * Check that exactly one message came since the last call of this function, or since the start, and
 * what it says.
 *
 * @param const char *name
 *   What was refused, for the pass or fail line.
 * @param int was_refused
 *   1 when the call reported the refusal; otherwise 0.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   0 when the call was refused with this message only; otherwise 1.
 */
int test_log_expect(const char *name, int was_refused, const char *reason);

/**
 * Check the same for a message that is too long: it says that its end is missing.
 *
 * @param const char *name
 *   What was refused, for the pass or fail line.
 * @param int was_refused
 *   1 when the call reported the refusal; otherwise 0.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   0 when the call was refused with this message only; otherwise 1.
 */
int test_log_expect_cut(const char *name, int was_refused, const char *reason);

/**
 * Tell whether exactly one message came since the last call of this function or of
 * test_log_expect().
 *
 * @return int
 *   1 when it did; otherwise 0.
 */
int test_log_take_one(void);

/**
 * Stop to keep the messages.
 */
void test_log_stop(void);

/**
 * Let each request for memory of a job fail, alone and with all after it, and check that the
 * library logs one message each time, no more and no less. It starts to keep the messages, and
 * stops it.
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
int test_log_expect_each_time(const char *name, allocator_job_function job, void *context);

#endif // TEST_LOG_H
