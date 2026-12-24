# -*- coding: utf-8 -*-
"""
Created on Wed Jun  9 16:40:32 2021

@author: vajra
"""

from PyQt5.QtCore import QObject, pyqtSignal

# =========================================================================== #    

class WorkerSignals(QObject):
    '''
    Defines the signals available from a running worker thread.

    Supported signals are:

    finished
        No data

    error
        str: '<exception type>: <message>' of a failed computation

    result
        object data returned from processing, anything

    '''
    finished = pyqtSignal()
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    text_progress = pyqtSignal(str)
    image_data = pyqtSignal(tuple)
    
# =========================================================================== # 