# -*- coding: utf-8 -*-
"""
Created on Mon Oct  11 12:42:14 2021

@author: vajramsrujan
"""

import traceback

from PyQt5.QtCore import QThread
from .WorkerSignals import WorkerSignals

# =========================================================================== #

class Worker(QThread): 
    
    def __init__(self, function, *args, **kwargs):
        
        QThread.__init__(self)
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.data = None
        
        self.signals = WorkerSignals()
        
    # ------------------------------------------- #   
    
    def run(self, **kwargs):
        # An exception leaving run() makes PyQt5 abort the whole program: report it instead
        try:
            self.data = self.function(self, *self.args, **self.kwargs)
        except Exception as exc:
            traceback.print_exc()
            self.signals.error.emit(f"{type(exc).__name__}: {exc}")
            return
        # Emit full data tuple to support optional binned_data (backward compatible in receiver)
        self.signals.image_data.emit(self.data)

# =========================================================================== #