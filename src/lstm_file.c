#include <allocator.h>
#include <filehelper.h>
#include <logger.h>
#include "../include/lstm.h"

/** {@inheritdoc} */
struct lstm_cell *lstm_file_open(const char *filepath) {
  if (filepath == NULL) {
    logger_log(LOGGER_ERROR, "lstm", "There is no path of a file to read a cell from.", 0);
    return NULL;
  }
  char *data = file_get_contents(filepath);
  if (data == NULL) {
    logger_log(LOGGER_ERROR, "lstm", "The file of a cell can't be read.", 0);
    return NULL;
  }

  // A text that isn't a cell is refused.
  struct lstm_cell *cell = lstm_unserialize(data);
  allocator_free(data);
  return cell;
}

/** {@inheritdoc} */
int lstm_file_save(const struct lstm_cell *cell, const char *filepath) {
  if (cell == NULL || filepath == NULL) {
    logger_log(LOGGER_ERROR, "lstm", "Saving a cell needs the cell and the path of a file.", 0);
    return 1;
  }
  char *data = lstm_serialize(cell);
  if (data == NULL) {
    logger_log(LOGGER_ERROR, "lstm", "The cell can't be written as text.", 0);
    return 1;
  }
  int result = file_put_contents(filepath, data);
  allocator_free(data);
  if (result != WRITE_SUCCESS) {
    logger_log(LOGGER_ERROR, "lstm", "The file of a cell can't be written.", 0);
    return 1;
  }
  return 0;
}
