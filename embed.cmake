execute_process(COMMAND "${BIN2C}" --name "${NAME}" --type longlong "${FAT}"
                OUTPUT_FILE "${DEST}" COMMAND_ERROR_IS_FATAL ANY)
