#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include "../include/lstm.h"
#include "../src/lstm_cell_trainable_params.h"
#include "lstm_cell_unit_tests.h"

/**
 * A generator that returns a fixed sequence of values, in order, and repeats it.
 */
struct stub_generator {

  /**
   * The values to return, in order.
   *
   * @var double values[5].
   */
  double values[5];

  /**
   * How many values the sequence holds.
   *
   * @var int count.
   */
  int count;

  /**
   * The index of the next value to return.
   *
   * @var int index.
   */
  int index;
};

/**
 * Return the next value of a stub generator, repeating its sequence.
 *
 * @param void *state
 *   The stub generator.
 *
 * @return double
 *   The next value, in [0, 1).
 */
static double stub_uniform(void *state) {
  // Read the generator state.
  struct stub_generator *generator = state;
  // Take the next value, wrapping to the start of the sequence.
  double value = generator->values[generator->index % generator->count];
  generator->index += 1;
  return value;
}

/**
 * Check a double against its expected value within a small tolerance.
 *
 * @param const char *name
 *   What the value is, for the failure message.
 * @param double actual
 *   The value the code gave.
 * @param double expected
 *   The value worked out by hand.
 *
 * @return int
 *   1 when the value differs; otherwise 0.
 */
static int expect_double(const char *name, double actual, double expected) {
  // Compare within the tolerance for values that go through arithmetic. NaN is never within it.
  int is_right = fabs(actual - expected) <= 0.000000000001;
  if (is_right == 0) {
    printf("Failed: %s is %f, expected %f.\n", name, actual, expected);
    return 1;
  }
  return 0;
}

/**
 * Check that every entry of a matrix is exactly zero.
 *
 * @param const char *name
 *   What the matrix is, for the failure message.
 * @param struct matrix *matrix
 *   The matrix to check.
 *
 * @return int
 *   1 when an entry differs from zero; otherwise 0.
 */
static int expect_matrix_all_zero(const char *name, struct matrix *matrix) {
  // Walk every row and column.
  for (int row = 0; row < matrix->rows; row += 1) {
    for (int column = 0; column < matrix->columns; column += 1) {
      double *entry = matrix_get(matrix, row, column);
      if (entry == NULL || *entry != 0.0) {
        printf("Failed: %s is not zero at row %d, column %d.\n", name, row, column);
        return 1;
      }
    }
  }
  return 0;
}

/**
 * Check that every entry of a vector is exactly zero.
 *
 * @param const char *name
 *   What the vector is, for the failure message.
 * @param struct vector *vector
 *   The vector to check.
 *
 * @return int
 *   1 when an entry differs from zero; otherwise 0.
 */
static int expect_vector_all_zero(const char *name, struct vector *vector) {
  // Walk every entry.
  for (int index = 0; index < vector->capacity; index += 1) {
    double *entry = vector_get(vector, index);
    if (entry == NULL || *entry != 0.0) {
      printf("Failed: %s is not zero at index %d.\n", name, index);
      return 1;
    }
  }
  return 0;
}

/**
 * Check that a new cell takes its initial weights from the caller's generator.
 *
 * @return int
 *   1 when a check failed; otherwise 0.
 */
static int test_create_uses_generator(void) {
  // Set up the generator: 0.25, 0.5, 0.75, then the sequence repeats.
  struct stub_generator generator = {{0.25, 0.5, 0.75}, 3, 0};
  // Create a cell of one unit, one input, one output and one state.
  struct lstm_cell *cell = lstm_cell_create(1, 1, 1, 1, 0.1, stub_uniform, &generator);
  if (cell == NULL) {
    printf("Failed: lstm_cell_create with a generator returned NULL.\n");
    return 1;
  }
  // The weights are filled row by row from the generator, scaled into [0, 1).
  int failures = 0;
  failures += expect_double("w_f entry 0", cell->params->w_f->items[0], 0.25);
  failures += expect_double("w_f entry 1", cell->params->w_f->items[1], 0.5);
  failures += expect_double("w_i entry 0", cell->params->w_i->items[0], 0.75);
  failures += expect_double("w_i entry 1", cell->params->w_i->items[1], 0.25);
  failures += expect_double("w_y entry 0", cell->params->w_y->items[0], 0.75);
  // The biases start at zero.
  failures += expect_double("b_f entry 0", cell->params->b_f->items[0], 0.0);
  failures += expect_double("b_y entry 0", cell->params->b_y->items[0], 0.0);
  // The measures and the learning rate are kept.
  failures += expect_double("learning_rate", cell->learning_rate, 0.1);
  failures += expect_double("min", cell->min, 0.0);
  failures += expect_double("max", cell->max, 1.0);
  failures += expect_double("offset", cell->offset, 0.0);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that a new cell is refused without a generator and with bad measures.
 *
 * @return int
 *   1 when a check failed; otherwise 0.
 */
static int test_create_refuses_bad_calls(void) {
  // A missing generator gives no initial weights, so the cell is refused.
  struct lstm_cell *no_generator = lstm_cell_create(1, 1, 1, 1, 0.1, NULL, NULL);
  if (no_generator != NULL) {
    printf("Failed: lstm_cell_create with a NULL generator did not return NULL.\n");
    lstm_cell_destroy(no_generator);
    return 1;
  }
  // A non-positive number of units is refused on its own.
  struct stub_generator generator = {{0.5, 0.5, 0.5}, 3, 0};
  struct lstm_cell *bad_units = lstm_cell_create(0, 1, 1, 1, 0.1, stub_uniform, &generator);
  if (bad_units != NULL) {
    printf("Failed: lstm_cell_create with zero units did not return NULL.\n");
    lstm_cell_destroy(bad_units);
    return 1;
  }
  // So is a learning rate below zero.
  struct lstm_cell *bad_rate = lstm_cell_create(1, 1, 1, 1, -0.1, stub_uniform, &generator);
  if (bad_rate != NULL) {
    printf("Failed: lstm_cell_create with a negative learning rate did not return NULL.\n");
    lstm_cell_destroy(bad_rate);
    return 1;
  }
  return 0;
}

/**
 * Run a cell over a sequence of two steps, whose inputs are 1 and -0.5.
 *
 * @param struct lstm_cell *cell
 *   The cell, with two units and one input.
 *
 * @return int
 *   0 on success; otherwise 1.
 */
static int forward_two_steps(struct lstm_cell *cell) {
  struct vector *inputs[] = {vector_create(1), vector_create(1)};
  // A vector that couldn't be created is refused too.
  int fill_status = vector_fill(inputs[0], 1.0) + vector_fill(inputs[1], -0.5);
  int status = 1;
  if (fill_status == 0) {
    status = lstm_cell_forward(cell, inputs);
  }
  vector_destroy(inputs[0]);
  vector_destroy(inputs[1]);
  return status;
}

/**
 * Check the numbers of a forward pass. Each gate has other weights, so a wrong activation and
 * two gates that change places give other numbers.
 *
 * The expected values come from a program of its own, which calculates the same formulas with
 * 45 decimal digits.
 *
 * @return int
 *   The number of failed checks.
 */
static int test_forward_values(void) {
  struct stub_generator generator = {{0.1, 0.3, 0.5, 0.7, 0.9}, 5, 0};
  // Two steps, one input, one output and two states.
  struct lstm_cell *cell = lstm_cell_create(2, 1, 1, 2, 0.1, stub_uniform, &generator);
  if (cell == NULL || lstm_cell_init(cell) != 0 || forward_two_steps(cell) != 0) {
    printf("Failed: the forward pass over two steps did not succeed.\n");
    lstm_cell_destroy(cell);
    return 1;
  }
  int failures = 0;
  failures += expect_double("output of step 1", cell->timestamps[0]->output->items[0], 0.16005579906166814);
  failures += expect_double("cell state 0 of step 2", cell->timestamps[1]->out_c->items[0], 0.089091585307065305);
  failures += expect_double("cell state 1 of step 2", cell->timestamps[1]->out_c->items[1], 0.040919213386505941);
  failures += expect_double("hidden state 0 of step 2", cell->timestamps[1]->out_h->items[0], 0.040221498464279137);
  failures += expect_double("hidden state 1 of step 2", cell->timestamps[1]->out_h->items[1], 0.020091489988041333);
  failures += expect_double("output of step 2", cell->timestamps[1]->output->items[0], 0.03820849761665536);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Prepare the input vector for the zero-gradient test.
 *
 * @return struct vector*
 *   The input vector, otherwise NULL.
 */
static struct vector *prepare_input_vector(void) {
  // Create the input vector.
  struct vector *input = vector_create(1);
  if (input == NULL) {
    return NULL;
  }
  // Fill it with a sentinel no expected result holds, then set the real value, so a fill that adds instead of overwriting shows.
  int fill_status = vector_fill(input, 99.0);
  double *input_entry = vector_set(input, 0, 0.0);
  if (fill_status != 0 || input_entry == NULL) {
    vector_destroy(input);
    return NULL;
  }
  return input;
}

/**
 * Prepare the expected output vector for the zero-gradient test: exactly what
 * the forward pass predicted at the first timestamp.
 *
 * @param struct lstm_cell *cell
 *   The cell after the forward pass.
 *
 * @return struct vector*
 *   The expected output vector, otherwise NULL.
 */
static struct vector *prepare_expected_vector(struct lstm_cell *cell) {
  // Create the expected output vector.
  struct vector *expected = vector_create(1);
  double *predicted_entry = vector_get(cell->timestamps[0]->output, 0);
  if (expected == NULL || predicted_entry == NULL) {
    vector_destroy(expected);
    return NULL;
  }
  // Fill it with a sentinel no expected result holds, then set the real value, so a fill that adds instead of overwriting shows.
  int fill_status = vector_fill(expected, 99.0);
  double *expected_entry = vector_set(expected, 0, *predicted_entry);
  if (fill_status != 0 || expected_entry == NULL) {
    vector_destroy(expected);
    return NULL;
  }
  return expected;
}

/**
 * Check that every gradient matrix and bias vector is exactly zero.
 *
 * @param struct lstm_cell_trainable_params *gradients
 *   The gradients to check.
 *
 * @return int
 *   1 when a check failed; otherwise 0.
 */
static int expect_gradients_zero(struct lstm_cell_trainable_params *gradients) {
  // Check every matrix and every bias.
  int failures = 0;
  failures += expect_matrix_all_zero("gradient w_f", gradients->w_f);
  failures += expect_matrix_all_zero("gradient w_i", gradients->w_i);
  failures += expect_matrix_all_zero("gradient w_c", gradients->w_c);
  failures += expect_matrix_all_zero("gradient w_o", gradients->w_o);
  failures += expect_matrix_all_zero("gradient w_y", gradients->w_y);
  failures += expect_vector_all_zero("gradient b_f", gradients->b_f);
  failures += expect_vector_all_zero("gradient b_i", gradients->b_i);
  failures += expect_vector_all_zero("gradient b_c", gradients->b_c);
  failures += expect_vector_all_zero("gradient b_o", gradients->b_o);
  failures += expect_vector_all_zero("gradient b_y", gradients->b_y);
  return failures;
}

/**
 * Check that the gradients start at zero: with an expected output equal to the
 * prediction, every gradient is zero, which a random start would spoil.
 *
 * @return int
 *   1 when a check failed; otherwise 0.
 */
static int test_backward_starts_at_zero(void) {
  // Set up a generator that always returns 0.5, so all weights are 0.5.
  struct stub_generator generator = {{0.5, 0.5, 0.5}, 1, 0};
  struct lstm_cell *cell = lstm_cell_create(1, 1, 1, 1, 0.1, stub_uniform, &generator);
  if (cell == NULL || lstm_cell_init(cell) != 0) {
    printf("Failed: could not create and initialize a cell.\n");
    lstm_cell_destroy(cell);
    return 1;
  }
  struct vector *input = prepare_input_vector();
  if (input == NULL) {
    printf("Failed: could not prepare the input vector.\n");
    lstm_cell_destroy(cell);
    return 1;
  }
  // Run the forward pass, then expect exactly what it predicted.
  struct vector *inputs[] = {input};
  if (lstm_cell_forward(cell, inputs) != 0) {
    printf("Failed: the forward pass did not succeed.\n");
    vector_destroy(input);
    lstm_cell_destroy(cell);
    return 1;
  }
  struct vector *expected = prepare_expected_vector(cell);
  if (expected == NULL) {
    printf("Failed: could not prepare the expected output vector.\n");
    vector_destroy(input);
    lstm_cell_destroy(cell);
    return 1;
  }
  struct vector *outputs[] = {expected};
  // The error is zero, so every gradient must be zero.
  struct lstm_cell_trainable_params *gradients = lstm_cell_backward(cell, inputs, outputs);
  if (gradients == NULL) {
    printf("Failed: lstm_cell_backward returned NULL.\n");
    vector_destroy(expected);
    vector_destroy(input);
    lstm_cell_destroy(cell);
    return 1;
  }
  int failures = expect_gradients_zero(gradients);
  lstm_cell_trainable_params_destroy(gradients);
  vector_destroy(expected);
  vector_destroy(input);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that a serialized cell reads back with the same measures and weights.
 *
 * @return int
 *   1 when a check failed; otherwise 0.
 */
static int test_serialize_roundtrip(void) {
  // Set up the generator: 0.25, 0.5, 0.75, then the sequence repeats.
  struct stub_generator generator = {{0.25, 0.5, 0.75}, 3, 0};
  struct lstm_cell *cell = lstm_cell_create(1, 1, 1, 1, 0.125, stub_uniform, &generator);
  if (cell == NULL) {
    printf("Failed: could not create a cell to serialize.\n");
    return 1;
  }
  char *data = lstm_serialize(cell);
  if (data == NULL) {
    printf("Failed: lstm_serialize returned NULL.\n");
    lstm_cell_destroy(cell);
    return 1;
  }
  struct lstm_cell *restored = lstm_unserialize(data);
  allocator_free(data);
  if (restored == NULL) {
    printf("Failed: lstm_unserialize returned NULL.\n");
    lstm_cell_destroy(cell);
    return 1;
  }
  int failures = 0;
  failures += expect_double("restored learning_rate", restored->learning_rate, 0.125);
  failures += expect_double("restored w_f entry 0", restored->params->w_f->items[0], 0.25);
  failures += expect_double("restored w_f entry 1", restored->params->w_f->items[1], 0.5);
  failures += expect_double("restored w_i entry 0", restored->params->w_i->items[0], 0.75);
  lstm_cell_destroy(restored);
  lstm_cell_destroy(cell);
  return failures;
}

/** {@inheritdoc} */
int run_lstm_cell_unit_tests(void) {
  // Run each test and count its failures.
  int failures = 0;
  failures += test_create_uses_generator();
  failures += test_create_refuses_bad_calls();
  failures += test_forward_values();
  failures += test_backward_starts_at_zero();
  failures += test_serialize_roundtrip();
  if (failures != 0) {
    printf("LSTM cell unit tests failed: %d check(s) failed.\n", failures);
    return EXIT_FAILURE;
  }
  printf("LSTM cell unit tests passed.\n");
  return EXIT_SUCCESS;
}
