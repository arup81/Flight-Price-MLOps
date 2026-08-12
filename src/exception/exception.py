import sys


class FlightPriceException(Exception):
    def __init__(self, error_message, error_details: sys):
        _, _, exc_tb = error_details.exc_info()

        self.file_name = exc_tb.tb_frame.f_code.co_filename
        self.line_number = exc_tb.tb_lineno

        self.message = (
            f"Error occurred in [{self.file_name}] "
            f"at line [{self.line_number}] : {error_message}"
        )

        super().__init__(self.message)

    def __str__(self):
        return self.message