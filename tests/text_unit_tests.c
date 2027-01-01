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
 * @file text_unit_tests.c
 * @brief The tests of a cell, a model and a pair as a text, when the stream doesn't take it. What
 *   they write is compared with tests/expected/print.txt.
 */

#include <stdbool.h>
#include <stdio.h>
#include <test.h>
#include <test_files.h>
#include "samples.h"
#include "text_unit_tests.h"

/**
 * Room for each of the texts here.
 */
#define BUFFER_SIZE 8192

/**
 * What can be written as a text. Two of the three are NULL.
 */
struct written_object {

  /**
   * What it is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * A cell.
   *
   * @var const struct lstm_cell *cell.
   */
  const struct lstm_cell *cell;

  /**
   * A model.
   *
   * @var const struct lstm_model *model.
   */
  const struct lstm_model *model;

  /**
   * A pair.
   *
   * @var const struct lstm_pair *pair.
   */
  const struct lstm_pair *pair;
};

/**
 * Write one of the objects.
 *
 * @param const struct written_object *object
 *   The object.
 * @param FILE *stream
 *   The stream.
 *
 * @return enum lstm_status
 *   What its function says.
 */
static enum lstm_status write_object(const struct written_object *object, FILE *stream) {
  if (object->cell != NULL) {
    return lstm_cell_write_text(object->cell, stream);
  }
  return (object->model != NULL) ? lstm_model_write_text(object->model, stream) : lstm_pair_write_text(object->pair, stream);
}

/**
 * Write an object to a disk that fills up, at each place of its text in turn.
 *
 * @param const struct written_object *object
 *   The object.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_full_disks(const struct written_object *object) {
  static char buffer[BUFFER_SIZE];
  FILE *stream = tmpfile();
  if (stream == NULL) {
    return unit_test_report(object->name, "there is a file for it", false);
  }
  enum lstm_status status = write_object(object, stream);
  long length = ftell(stream);
  size_t right_count = 0;
  enum lstm_status whole_status = LSTM_NO_MEMORY;
  int close_result = fclose(stream);
  for (long room = 0; room <= length && length < BUFFER_SIZE; room++) {
    stream = unit_test_open_nearly_full_disk(buffer, BUFFER_SIZE, (size_t)room);
    if (stream == NULL) {
      continue;
    }
    enum lstm_status room_status = write_object(object, stream);
    if (room == length) {
      whole_status = room_status;
    } else {
      right_count += (room_status == LSTM_WRITE_FAILED) ? 1 : 0;
    }
    (void)fclose(stream); // It always fails: the disk is full.
  }
  unit_test_begin_case(object->name);
  size_t failures = unit_test_report("its text", "it is written", status == LSTM_OK && close_result == 0);
  failures += unit_test_report("its text", "it has a length that the buffer can hold", length > 500 && length < BUFFER_SIZE);
  failures += sample_check_status("a disk with room for all of it", whole_status, LSTM_OK);
  failures += unit_test_size("disks that fill up in its text, at each place in turn", right_count, (size_t)length);
  unit_test_end_case();
  return failures;
}

/**
 * Check the calls with something missing.
 *
 * @param const struct written_object *objects
 *   A cell, a model and a pair.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_missing_arguments(const struct written_object *objects) {
  FILE *stream = tmpfile();
  if (stream == NULL) {
    return unit_test_report("the texts of nothing", "there is a file for them", false);
  }
  const enum lstm_status statuses[] = {
    lstm_cell_write_text(NULL, stream),
    lstm_model_write_text(NULL, stream),
    lstm_pair_write_text(NULL, stream),
    lstm_cell_write_text(objects[0].cell, NULL),
    lstm_model_write_text(objects[1].model, NULL),
    lstm_pair_write_text(objects[2].pair, NULL),
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); i++) {
    unit_test_begin_numbered_case("a text with something missing, call", i);
    failures += sample_check_status("the status", statuses[i], LSTM_BAD_ARGUMENT);
    unit_test_end_case();
  }
  failures += unit_test_stream_text("the texts of nothing", stream, "");
  int close_result = fclose(stream);
  return failures + unit_test_int("closing their file", close_result, 0);
}

/** {@inheritdoc} */
size_t run_text_unit_tests(void) {
  const struct lstm_cell_shape shape = {.input_size = 2, .states_size = 3};
  const struct lstm_model_options model_options = {.input_size = 2, .states_size = 3, .output_size = 2, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.5, .gradient_limit = 1.0};
  const struct lstm_pair_options pair_options = {.input_size = 2, .states_size = 2, .class_count = 3, .learning_rates = {.encoder = 0.5, .decoder = 0.25}, .gradient_limit = 1.0};
  struct lstm_cell *cell = sample_create_cell(&shape, 5);
  struct lstm_model *model = sample_create_model(&model_options, 6);
  struct lstm_pair *pair = sample_create_pair(&pair_options, 7);
  const struct written_object objects[] = {{.name = "a cell", .cell = cell}, {.name = "a model", .model = model}, {.name = "a pair", .pair = pair}};
  size_t failures = check_missing_arguments(objects);
  for (size_t i = 0; i < sizeof(objects) / sizeof(objects[0]); i++) {
    failures += check_full_disks(&objects[i]);
  }
  lstm_cell_destroy(&cell);
  lstm_model_destroy(&model);
  lstm_pair_destroy(&pair);
  return failures;
}
