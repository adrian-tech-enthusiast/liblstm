/**
 * For mkdir(), which is POSIX and not C.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <allocator.h>
#include <filehelper.h>
#include <prng.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_model.h"
#include "../src/lstm_pair.h"
#include "lstm_pair_file_unit_tests.h"
#include "test_log.h"
#include "test_memory.h"
#include "test_sequence.h"

/**
 * The folder of these tests, in the folder in which they run, and the files in it.
 */
#define TEST_FOLDER "build/pair-file-test"
#define TEST_PATH TEST_FOLDER "/pair.json"
#define TEST_SECOND_PATH TEST_FOLDER "/second.json"

/**
 * More rounds than any job here has requests for memory.
 */
#define MOST_ROUNDS 5000

/**
 * Room for the name of a check, and for the text of a small pair.
 */
#define NAME_SIZE 128
#define TEXT_SIZE 1024

/**
 * How many steps the answer has that the small pair gives.
 */
#define ANSWER_STEPS 3

/**
 * An encoder with one input, one state and one output, and a decoder with one state and two classes. Every
 * number was written by hand.
 */
#define ENCODER_TEXT "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":1,\"output\":0,\"learning_rate\":0.5,\"gradient_limit\":0,\"w_f\":[[0,0]],\"b_f\":[0],\"w_i\":[[0,0]],\"b_i\":[0],\"w_c\":[[1,0]],\"b_c\":[0],\"w_o\":[[0,0]],\"b_o\":[0],\"w_y\":[[2]],\"b_y\":[0.25]}"
#define DECODER_TEXT "{\"format\":1,\"input_size\":2,\"states_size\":1,\"output_size\":2,\"output\":2,\"learning_rate\":0.25,\"gradient_limit\":0,\"w_f\":[[0,0,0]],\"b_f\":[0],\"w_i\":[[0,0,0]],\"b_i\":[0],\"w_c\":[[-4,1,0.5]],\"b_c\":[0],\"w_o\":[[0,0,0]],\"b_o\":[0],\"w_y\":[[3],[-3]],\"b_y\":[0,0.125]}"

/**
 * An encoder with two states, and a decoder that reads one number.
 */
#define TWO_STATES_ENCODER_TEXT "{\"format\":1,\"input_size\":1,\"states_size\":2,\"output_size\":1,\"output\":0,\"learning_rate\":0.5,\"gradient_limit\":0,\"w_f\":[[0,0,0],[0,0,0]],\"b_f\":[0,0],\"w_i\":[[0,0,0],[0,0,0]],\"b_i\":[0,0],\"w_c\":[[0,0,0],[0,0,0]],\"b_c\":[0,0],\"w_o\":[[0,0,0],[0,0,0]],\"b_o\":[0,0],\"w_y\":[[0,0]],\"b_y\":[0]}"
#define ONE_INPUT_DECODER_TEXT "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":2,\"output\":2,\"learning_rate\":0.25,\"gradient_limit\":0,\"w_f\":[[0,0]],\"b_f\":[0],\"w_i\":[[0,0]],\"b_i\":[0],\"w_c\":[[0,0]],\"b_c\":[0],\"w_o\":[[0,0]],\"b_o\":[0],\"w_y\":[[0],[0]],\"b_y\":[0,0]}"

/**
 * The small pair.
 */
static const char small_pair[] = "{\"kind\":\"encoder-decoder\",\"format\":1,\"encoder\":" ENCODER_TEXT ",\"decoder\":" DECODER_TEXT "}";

/**
 * Its answer to the question 0.5, a row for each step, from the second program. The likeliest classes are
 * 0, 1 and 0.
 */
static const double small_answer[ANSWER_STEPS * 2] = {
  0.5753418397280327, 0.42465816027196734,
  0.20830146868534882, 0.7916985313146512,
  0.5754952125519186, 0.4245047874480814,
};

/**
 * A change that makes the text of the small pair wrong.
 */
struct wrong_text {

  /**
   * What is wrong then.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The part that is replaced. NULL for the whole text.
   *
   * @var const char *before.
   */
  const char *before;

  /**
   * What stands there instead.
   *
   * @var const char *after.
   */
  const char *after;

  /**
   * The words with which the message begins.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * The beginnings of the messages.
 */
#define KIND_REASON "The file doesn't hold an encoder-decoder"
#define FORMAT_REASON "The file of a pair has a format"
#define MODELS_REASON "The file of a pair needs two objects"
#define COUNT_REASON "The file of a pair has a member"
#define DECODER_REASON "The decoder of a pair gives classes"
#define NUMBER_REASON "The file of a model needs a number with this name"
#define WHOLE_REASON "The file of a model needs a whole number with this name"
#define MATRIX_REASON "The file of a model needs a matrix that fits its sizes, with this name"
#define LIST_REASON "The file of a model needs a list of numbers that fits its sizes, with this name"

/**
 * The changes, one for each kind of mistake.
 */
static const struct wrong_text wrong_texts[] = {
  {"the file of one model", NULL, ENCODER_TEXT, KIND_REASON},
  {"an empty object", NULL, "{}", KIND_REASON},
  {"a list", NULL, "[1]", KIND_REASON},
  {"no kind", "\"kind\":\"encoder-decoder\",", "", KIND_REASON},
  {"another kind", "\"encoder-decoder\"", "\"encoder\"", KIND_REASON},
  {"a kind that is a number", "\"encoder-decoder\"", "1", KIND_REASON},
  {"a kind that is null", "\"encoder-decoder\"", "null", KIND_REASON},
  {"a kind that is true", "\"encoder-decoder\"", "true", KIND_REASON},
  {"a kind that is a list", "\"encoder-decoder\"", "[\"encoder-decoder\"]", KIND_REASON},
  {"a kind that is an object", "\"encoder-decoder\"", "{\"a\":1}", KIND_REASON},
  {"no format", "\"format\":1,\"encoder\"", "\"encoder\"", WHOLE_REASON ": format"},
  {"a later format", "\"format\":1,\"encoder\"", "\"format\":2,\"encoder\"", FORMAT_REASON},
  {"an earlier format", "\"format\":1,\"encoder\"", "\"format\":0,\"encoder\"", FORMAT_REASON},
  {"no encoder", "\"encoder\":{", "\"question\":{", MODELS_REASON},
  {"no decoder", "\"decoder\":{", "\"answer\":{", MODELS_REASON},
  {"an encoder that is a number", ENCODER_TEXT, "1", MODELS_REASON},
  {"a decoder that is a list", DECODER_TEXT, "[1]", MODELS_REASON},
  {"an unknown member", "\"format\":1,\"encoder\"", "\"format\":1,\"attention\":1,\"encoder\"", COUNT_REASON},
  {"a member twice", "\"format\":1,\"encoder\"", "\"format\":1,\"format\":1,\"encoder\"", COUNT_REASON},
  {"an encoder without its learning rate", "\"learning_rate\":0.5,", "", NUMBER_REASON ": encoder.learning_rate"},
  {"a decoder with a wrong matrix", "\"w_f\":[[0,0,0]]", "\"w_f\":[[0,0]]", MATRIX_REASON ": decoder.w_f"},
  {"a decoder with a wrong bias", "\"b_y\":[0,0.125]", "\"b_y\":[0]", LIST_REASON ": decoder.b_y"},
  {"an encoder with a negative learning rate", "\"learning_rate\":0.5", "\"learning_rate\":-1", "A cell's learning rate must be"},
  {"models with different states", ENCODER_TEXT, TWO_STATES_ENCODER_TEXT, "The two models of a pair need the same states_size"},
  {"models with different limits", "\"learning_rate\":0.25,\"gradient_limit\":0", "\"learning_rate\":0.25,\"gradient_limit\":1", "The two models of a pair need the same gradient_limit"},
  {"a decoder without classes", "\"output\":2", "\"output\":0", DECODER_REASON},
  {"a decoder that can't read its classes", DECODER_TEXT, ONE_INPUT_DECODER_TEXT, DECODER_REASON},
};

/**
 * Write a text into a file, and open it as a pair.
 *
 * @param const char *text
 *   The text.
 *
 * @return struct lstm_pair*
 *   What lstm_pair_open() gives.
 */
static struct lstm_pair *open_text(const char *text) {
  if (file_put_contents(TEST_PATH, text) != 0) {
    (void)unit_test_report("the file of a pair", 0, "the test can write it");
    return NULL;
  }
  return lstm_pair_open(TEST_PATH);
}

/**
 * Check a file that was written by hand: its answer is the one of the second program, and it is saved as
 * the same text.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_file(void) {
  struct lstm_pair *pair = open_text(small_pair);
  struct matrix *input = matrix_create(1, 1);
  if (pair == NULL || input == NULL) {
    lstm_pair_destroy(pair);
    matrix_destroy(input);
    return unit_test_report("a pair written by hand", 0, "it can be opened");
  }
  input->items[0] = 0.5;
  struct matrix *answer = lstm_pair_predict(pair, input, ANSWER_STEPS);
  int failures = unit_test_report("a pair written by hand", answer != NULL, "it answers");
  if (answer != NULL) {
    failures += unit_test_array("a pair written by hand: the answer", answer->items, small_answer, sizeof(small_answer) / sizeof(small_answer[0]), 1e-15);
  }
  int status = lstm_pair_save(pair, TEST_SECOND_PATH);
  char *saved = file_get_contents(TEST_SECOND_PATH);
  failures += unit_test_report("a pair written by hand", status == 0, "it is saved again");
  failures += unit_test_text("a pair written by hand: the saved text", saved, small_pair);
  allocator_free(saved);
  matrix_destroy(answer);
  matrix_destroy(input);
  lstm_pair_destroy(pair);
  return failures;
}

/**
 * Compare the options of two models.
 *
 * @param const struct lstm_model_options *first
 *   The one.
 * @param const struct lstm_model_options *second
 *   The other.
 *
 * @return int
 *   1 when all are the same; otherwise 0.
 */
static int are_options_same(const struct lstm_model_options *first, const struct lstm_model_options *second) {
  if (first->input_size != second->input_size || first->states_size != second->states_size || first->output_size != second->output_size) {
    return 0;
  }
  return first->output == second->output && first->learning_rate == second->learning_rate && first->gradient_limit == second->gradient_limit;
}

/**
 * Compare the weights of two pairs.
 *
 * @param const struct lstm_pair *first
 *   The one.
 * @param const struct lstm_pair *second
 *   The other.
 *
 * @return int
 *   1 when all are the same, bit for bit; otherwise 0.
 */
static int are_weights_same(const struct lstm_pair *first, const struct lstm_pair *second) {
  int is_encoder_same = test_params_are_same(first->encoder->cell->params, second->encoder->cell->params);
  int is_decoder_same = test_params_are_same(first->decoder->cell->params, second->decoder->cell->params);
  return is_encoder_same != 0 && is_decoder_same != 0;
}

/**
 * Check that a trained pair comes back from its file as it was, and learns the same afterwards.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_round_trip(void) {
  static const double questions[] = {0.3, -0.2, 0.9, 0.1, -0.7, 0.6};
  static const double answers[] = {0.0, 1.0, 0.0, 1.0, 0.0, 0.0};
  const struct lstm_model_options encoder = {.input_size = 2, .states_size = 4, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1, .gradient_limit = 0.7};
  const struct lstm_model_options decoder = {.input_size = 3, .states_size = 4, .output_size = 3, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.3, .gradient_limit = 0.7};
  struct test_generator generator = {.seed = 91, .given_count = 0};
  struct matrix *input = matrix_from_array(questions, 3, 2);
  struct matrix *expected = matrix_from_array(answers, 2, 3);
  struct lstm_pair *pair = lstm_pair_create(&encoder, &decoder, test_generator_next, &generator);

  // A few trainings give the weights all their digits.
  int status = (pair == NULL || input == NULL || expected == NULL) ? 1 : 0;
  for (int update = 0; update < 5 && status == 0; update++) {
    status = lstm_pair_train(pair, &input, &expected, 1, NULL);
  }
  if (status == 0) {
    status = lstm_pair_save(pair, TEST_PATH);
  }
  struct lstm_pair *opened = (status == 0) ? lstm_pair_open(TEST_PATH) : NULL;
  int failures = unit_test_report("a trained pair", opened != NULL, "it is saved and opened");
  if (pair != NULL && opened != NULL) {
    // The options are those that the pair was created with.
    const struct lstm_model_options opened_encoder = lstm_internal_model_get_options(opened->encoder);
    const struct lstm_model_options opened_decoder = lstm_internal_model_get_options(opened->decoder);
    int is_same = are_options_same(&opened_encoder, &encoder);
    failures += unit_test_report("a trained pair", is_same, "the encoder has the same options");
    is_same = are_options_same(&opened_decoder, &decoder);
    failures += unit_test_report("a trained pair", is_same, "the decoder has the same options");
    is_same = are_weights_same(pair, opened);
    failures += unit_test_report("a trained pair", is_same, "the weights are the same, bit for bit");
    double loss = 0.0;
    double opened_loss = 1.0;
    status = lstm_pair_train(pair, &input, &expected, 1, &loss);
    status += lstm_pair_train(opened, &input, &expected, 1, &opened_loss);
    is_same = are_weights_same(pair, opened);
    failures += unit_test_report("a trained pair", status == 0 && loss == opened_loss && is_same != 0, "one more update gives the same loss and the same weights");
  }
  lstm_pair_destroy(opened);
  lstm_pair_destroy(pair);
  matrix_destroy(input);
  matrix_destroy(expected);
  return failures;
}

/**
 * Check that texts that aren't a pair are refused with their reason.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_wrong_texts(void) {
  int failures = 0;
  for (size_t i = 0; i < sizeof(wrong_texts) / sizeof(wrong_texts[0]); i++) {
    // What stands before the part, the new part, and what stands behind it.
    const struct wrong_text *wrong = &wrong_texts[i];
    const char *place = (wrong->before == NULL) ? small_pair : strstr(small_pair, wrong->before);
    size_t length = (wrong->before == NULL) ? strlen(small_pair) : strlen(wrong->before);
    char text[TEXT_SIZE];
    (void)snprintf(text, sizeof(text), "%.*s%s%s", (int)(place - small_pair), small_pair, wrong->after, &place[length]);
    struct lstm_pair *pair = open_text(text);
    failures += test_log_expect(wrong->name, pair == NULL, wrong->reason);
    lstm_pair_destroy(pair);
  }

  // A pair isn't one model.
  int is_written = file_put_contents(TEST_PATH, small_pair) == 0;
  struct lstm_model *model = lstm_model_open(TEST_PATH);
  failures += test_log_expect("a pair opened as one model", is_written != 0 && model == NULL, "The file holds an encoder-decoder");
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check that a file is refused when it is cut, at whatever place.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_cut_files(void) {
  char text[TEXT_SIZE];
  (void)snprintf(text, sizeof(text), "%s", small_pair);
  int opened_count = 0;
  int silent_count = 0;
  for (size_t length = sizeof(small_pair) - 1; length > 0; length--) {
    text[length - 1] = '\0';
    struct lstm_pair *pair = open_text(text);
    opened_count += (pair == NULL) ? 0 : 1;
    silent_count += (test_log_take() == 1) ? 0 : 1;
    lstm_pair_destroy(pair);
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%d of %zu are opened, and %d refused without one message", opened_count, sizeof(small_pair) - 1, silent_count);
  return unit_test_report("a pair that is cut at each place in turn", opened_count == 0 && silent_count == 0, name);
}

/**
 * Check what can't be saved or opened, and that an earlier file stays as it was.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_files(void) {
  struct lstm_pair *pair = open_text(small_pair);
  if (pair == NULL) {
    return unit_test_report("what can't be saved", 0, "the pair can be opened");
  }
  int status = lstm_pair_save(NULL, TEST_PATH);
  int failures = test_log_expect("saving without a pair", status, "Saving a pair needs");
  status = lstm_pair_save(pair, NULL);
  failures += test_log_expect("saving a pair without a path", status, "Saving a pair needs");
  status = lstm_pair_save(pair, TEST_FOLDER "/nowhere/pair.json");
  failures += test_log_expect("saving a pair in a folder that isn't there", status, "The file of a model can't be written");

  // A number that JSON can't write, in either model.
  double *const weights[] = {pair->encoder->cell->params->layers[LSTM_CELL_OUTPUT].bias->items, pair->decoder->cell->params->layers[LSTM_CELL_OUTPUT].bias->items};
  for (int i = 0; i < 2; i++) {
    double kept = weights[i][0];
    weights[i][0] = (double)NAN;
    status = lstm_pair_save(pair, TEST_PATH);
    failures += test_log_expect("saving a pair with a weight that isn't a number", status, "A model can't be written");
    weights[i][0] = kept;
  }
  char *text = file_get_contents(TEST_PATH);
  failures += unit_test_text("the earlier file of a pair", text, small_pair);
  allocator_free(text);
  lstm_pair_destroy(pair);

  // Files that can't be opened.
  pair = lstm_pair_open(NULL);
  failures += test_log_expect("opening a pair without a path", pair == NULL, "Opening a pair needs");
  lstm_pair_destroy(pair);
  pair = lstm_pair_open(TEST_FOLDER "/nowhere.json");
  failures += test_log_expect("opening a pair that isn't there", pair == NULL, "The file of a model can't be read");
  lstm_pair_destroy(pair);
  return failures;
}

/**
 * Open the small pair, and save it again.
 *
 * @param void *context
 *   Not read.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result open_and_save(void *context) {
  (void)context;
  struct lstm_pair *pair = lstm_pair_open(TEST_PATH);
  if (pair == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  int status = lstm_pair_save(pair, TEST_SECOND_PATH);
  lstm_pair_destroy(pair);
  return (status != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Check that each request for memory that fails is noticed and logged, and that nothing is left then.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_missing_memory(void) {
  if (file_put_contents(TEST_PATH, small_pair) != 0) {
    return unit_test_report("a pair's file without enough memory", 0, "the test can write the file");
  }
  struct allocator_counter *counter = test_memory_counter();
  struct allocator_counter_report report = allocator_counter_fail_each(counter, open_and_save, NULL, MOST_ROUNDS);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%zu requests failed in turn; wrong: %zu, the first one: %zu", report.failed_count, report.wrong_count, report.first_wrong);
  int failures = unit_test_report("opening and saving a pair", report.failed_count > 0 && report.wrong_count == 0, name);
  failures += test_memory_messages("the file of a pair says that the memory is missing", open_and_save, NULL);
  return failures;
}

/** {@inheritdoc} */
int run_lstm_pair_file_unit_tests(void) {
  (void)mkdir("build", 0755); // It is there already in most cases, as the folder below it.
  if (mkdir(TEST_FOLDER, 0755) != 0 && errno != EEXIST) {
    (void)unit_test_report("the file of a pair", 0, "the folder of the tests can be made");
    return EXIT_FAILURE;
  }
  int failures = check_known_file();
  failures += check_round_trip();
  failures += check_missing_memory();
  if (test_log_start() != 0) {
    return EXIT_FAILURE;
  }
  failures += check_wrong_texts();
  failures += check_cut_files();
  failures += check_refused_files();
  test_log_stop();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
