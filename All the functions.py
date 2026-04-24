import math
import numpy as np
import matplotlib.pyplot as plt
import geopack.geopack as gp
import scipy.integrate as sci
import datetime

def b_dip(r):
    #Gives dipole field using GSM position input
    B0 = 31100.  # equatorial field strength
    r_2 = np.dot(r, r)
    r_5 = r_2 ** (5 / 2.)
    return -B0 * np.array([3 * r[0] * r[2], 3 * r[1] * r[2], 3 * r[2] ** 2 - r_2]) / r_5


# standard eq for dipole in terms of just r
def b_dipmod(r):
    # gives modified dipole field found in Artemyev paper given GSM position input
    global B0x,sig,Lcs
    B0 = 31100.  # equatorial field strength
    r_2 = np.dot(r, r)
    r_5 = r_2 ** (5 / 2.)
    return np.array([(-B0 * 3 * r[0] * r[2]) / r_5 - B0x * np.tanh(r[2] / Lcs), -B0 * 3 * r[1] * r[2] / r_5,
                     -B0 * (3 * r[2] ** 2 - r_2) / r_5 ])

def b_circletest(r):
    return np.array([-1 * r[2],0,r[0]])  # test trace to give a circle in 2d only


def unit(fld):
    #Gives unit vector of 1 vector
    return fld / np.sqrt((np.dot(fld, fld)))



def trace3(r0,fld):
    #Updated trace method using proper Runge-Kutta for generalized magnetic field eq, works better than the Euler and traces
    # back to a certain radius in both directions so that we can get the field line of an arbitrary point. It also gets
    # returns a r1 and r2 in order in one direction, albeing using a clunky method usingindexing
    # PARAMETERS
    # r0: 3D numpy vector, initial position we want included in the field line we are tracing
    # fld: field model of our choosing. The field model itself is a function that takes gsm position input and
    # spits out a vector
    # RETURNS:
    # r1 : Array of numpy vectors which are the field at each point along the line, indexed the same as r2
    # r2 : Array of numpy vectors which are the position of points along the field line, indexed by i, same as r1
    # indexing of r1 and r2 is equivalent to distance along the field line
    global N
    r1 = np.zeros((N, 3))  # holds field strength values
    r2 = np.zeros((N, 3))  # holds points on field lines
    j = N -1
    i = 0
    k = -1
    h = 0.001
    while k < 2:
        r = r0
        flag = 1
        while i < N - 1 and flag:
            r1[i] = fld(r)
            r2[i] = r
            dr1, h = tracediff(r,fld,10,1e-5,h)
            r = r + k * dr1
            if math.sqrt(np.dot(r2[i], r2[i])) <= 0.5 or math.sqrt(np.dot(r2[i], r2[i])) >= 1000:
                flag = 0
            i += 1
        l = 0
        if k < 0: # flips the order of the r1 and r2 arrays, requires that k = -1 initially or else it'll flip all of it and we get to net 0
            q = N - 1
            while l <= i / 2:
                r1[q] = r1[i - 1 - l]
                r1[i - 1 - l] = r1[l]
                r1[l] = r1[q]
                r2[q] = r2[i - 1 - l]
                r2[i - 1 - l] = r2[l]
                r2[l] = r2[q]
                l += 1
            r1[q] = [0, 0, 0]
            r2[q] = [0, 0, 0]
            r1 = k * r1
            i -= 1
        k += 2
    # need to break at this point, clip off values that are more than Bmirror after calculating it using r1, THEN we can
    #continue tracing withsmaller h
    while j >= i:  # deletes extra 0s at end of the arrays
        r1 = np.delete(r1, [j], axis=0)
        r2 = np.delete(r2, [j], axis=0)
        j = j - 1
    return r1, r2


def trace4(r0,fld,dir,r1 = np.empty([0,3]),r2= np.empty([0,3])): # adpative step size
    #Updated trace method using proper Runge-Kutta for generalized magnetic field eq, works better than the Euler and traces
    # back to a certain radius in both directions so that we can get the field line of an arbitrary point. It also gets
    # returns a r1 and r2 in order in one direction, albeit using a clunky method using indexing
    # PARAMETERS
    # r0: 3D numpy vector, initial position we want included in the field line we are tracing
    # fld: field model of our choosing. The field model itself is a function that takes gsm position input and
    # spits out a vector
    # r1 and r2 are preexisting arrays, of length N, dimension 3, preallocate
    # dir is direction along field line where you are tracing, depends on which direction you want to go in
    # i is current index where the arrays are
    # RETURNS:
    # r1 : Array of numpy vectors which are the field at each point along the line, indexed the same as r2
    # r2 : Array of numpy vectors which are the position of points along the field line, indexed by i, same as r1
    # indexing of r1 and r2 is equivalent to distance along the field line
    global N
    r3 = np.zeros((N,3))
    r4 = np.zeros((N,3)) #preallocate for r3 and r4, will delete extras later
    h = 0.01 #initial step size
    r = r0 #sets our position to initial position
    flag = 1 #flag for stopping process based on distance from earth / earths core
    i = int(np.size(r1) /3) # size of the imported r1 and r2 arrays
    while i < N - 1 and flag:# while loop for tracing
        r3[i] = fld(r)
        r4[i] = r
        dr1,dr2, h = tracediff(r,fld,dir,10,1e-5,h)
        r = r + dir * dr1
        if math.sqrt(np.dot(r4[i], r4[i])) <= 0.5 or math.sqrt(np.dot(r4[i], r4[i])) >= 1000:
            flag = 0
        i += 1
    l = 0
    if dir < 0: # flips the order of the r1 and r2 arrays, requires that k = -1 initially or else it'll flip all of it and we get to net 0
        q = N - 1
        while l <= i / 2:
            r3[q] = r3[i - 1 - l]
            r3[i - 1 - l] = r3[l]
            r3[l] = r3[q]
            r4[q] = r4[i - 1 - l]
            r4[i - 1 - l] = r4[l]
            r4[l] = r4[q]
            l += 1
        r3[q] = [0, 0, 0]
        r4[q] = [0, 0, 0]
        r3 = dir * r3
        i -= 1
    j = N - 1
    while j > -1 :
        if np.sqrt(np.dot(r4[j],r4[j])) < 0.1:
            r3 = np.delete(r3, [j], axis=0)
            r4 = np.delete(r4, [j], axis=0)
        j = j -1
    if dir < 0:
        if len(r1) != 0:
            r1 = np.delete(r1, [0], axis=0)
            r2 = np.delete(r2, [0], axis=0)
        res1 = np.concatenate((r3, r1), axis=0)
        res2 = np.concatenate((r4, r2), axis=0)
    else:
        if len(r1) != 0:
            agh = len(r1)
            r1 = np.delete(r1, [agh - 1], axis=0)
            r2 = np.delete(r2, [agh - 1], axis=0)
        res1 = np.concatenate((r1, r3), axis=0)
        res2 = np.concatenate((r2, r4), axis=0)
    return res1, res2


def trace4test(r0,fld,dir,r1 = np.empty([0,3]),r2= np.empty([0,3])): # adpative step size
    #Updated trace method using proper Runge-Kutta for generalized magnetic field eq, works better than the Euler and traces
    # back to a certain radius in both directions so that we can get the field line of an arbitrary point. It also gets
    # returns a r1 and r2 in order in one direction, albeing using a clunky method usingindexing
    # PARAMETERS
    # r0: 3D numpy vector, initial position we want included in the field line we are tracing
    # fld: field model of our choosing. The field model itself is a function that takes gsm position input and
    # spits out a vector
    # r1 and r2 are preexisting arrays, of length N, dimension 3, preallocated, that store existing field and position arrays
    # that you can append using this routine
    # dir is direction along field line where you are tracing, depends on which direction you want to go in
    # RETURNS:
    # res1 : Array of numpy vectors which are the field at each point along the line, indexed the same as r2
    # res2 : Array of numpy vectors which are the position of points along the field line, indexed by i, same as r1
    # indexing of res1 and res2 is equivalent to distance along the field line

    # must call this routine for each direction you are tracing in, allows one to do Bm tracing independently of eachother
    global N
    r3 = np.zeros((N,3))
    r4 = np.zeros((N,3)) #preallocate for r3 and r4, will delete extras later
    r = r0 #sets our position to initial position
    flag = 1 #flag for stopping process based on distance from earth / earths core
    h = 0.001 #initial step size
    size = int(np.size(r1) /3) #length of r1 and r2 arrays, currently unused since we dont need to modify or flip them
    j = N - 1  # max index of r3 and r4
    i = 0 #counter that will end up storing the index of the final entry made in the r3 and r4 arrays
    while i < N - 1 and flag: #loop for tracing, updates our result arrays every loop
        r3[i] = fld(r) #updates field array
        r4[i] = r #updates position array
        dr1,dr2,h = tracediff(r,fld,dir,10,1e-7,h) # using adaptive step size for optimized speed and accuracy
        # gives difference in r based on field there
        r = r + dr1 # updates r
        if math.sqrt(np.dot(r4[i], r4[i])) <= 0.5 or math.sqrt(np.dot(r4[i], r4[i])) >= 1000:
            flag = 0 # checks if new r is to close to origin or too far away, exits if thats the case
        i += 1
    while j > -1: # as long as j is smaller than the max index of the r3 and r4 arrays
        if np.sqrt(np.dot(r4[j], r4[j])) < 0.01:# Deletes if the mag is smaller than a certain value, takes out zeros
            r3 = np.delete(r3, [j], axis=0)
            r4 = np.delete(r4, [j], axis=0)
        j = j - 1
    l = 0 #Order reversal index
    if dir < 0: # flips the order of the r3 and r4 arrays, requires that k = -1 initially or else it'll flip all of it and we get to net 0
        temp = np.empty([0,3]) # stores value for swap
        while l <= i / 2: # only goes up to half of the total length of the r3 and r4 arrays
            temp = np.copy(r3[i - 1 - l])
            r3[i - 1 - l] = np.copy(r3[l])
            r3[l] = np.copy(temp)
            temp = np.copy(r4[i - 1 - l])
            r4[i - 1 - l] = np.copy(r4[l])
            r4[l] = np.copy(temp)
            l += 1
        r3 = dir * r3 #reverses sign of field so field values are accurate for the tracing, since we traced in the oppsote direction
    if dir < 0: #concatenation routine for if direction is reversed
        if len(r1) != 0: # if r1 is not length 0, the first point is deleted so as to ensure its not counted twice in the
            # integration stuff. Could be better
            r1 = np.delete(r1, [0], axis=0)
            r2 = np.delete(r2, [0], axis=0)
        res1 = np.concatenate((r3, r1), axis=0) # puts the arrays together in reverse order
        res2 = np.concatenate((r4, r2), axis=0)
    else:# concatenation for forward direction
        if len(r1) != 0:
            agh = len(r1)
            r1 = np.delete(r1, [agh - 1], axis=0) # same as first one, only that it deletes the last value
            r2 = np.delete(r2, [agh - 1], axis=0)
        res1 = np.concatenate((r1, r3), axis=0) # puts the arrays together in forward order
        res2 = np.concatenate((r2, r4), axis=0)
    return res1, res2


def trace5test(r0,fld,dir,r1 = np.empty([0,3]),r2= np.empty([0,3])):
    # Updated trace method using proper Runge-Kutta for generalized magnetic field eq, works better than the Euler and traces
    # back to a certain radius in both directions so that we can get the field line of an arbitrary point. It also gets
    # returns a r1 and r2 in order in one direction, albeing using a clunky method usingindexing
    # PARAMETERS
    # r0: 3D numpy vector, initial position we want included in the field line we are tracing
    # fld: field model of our choosing. The field model itself is a function that takes gsm position input and
    # spits out a vector
    # r1 and r2 are preexisting arrays, of length N, dimension 3, preallocated, that store existing field and position arrays
    # that you can append using this routine
    # dir is direction along field line where you are tracing, depends on which direction you want to go in
    # RETURNS:
    # res1 : Array of numpy vectors which are the field at each point along the line, indexed the same as r2
    # res2 : Array of numpy vectors which are the position of points along the field line, indexed by i, same as r1
    # indexing of res1 and res2 is equivalent to distance along the field line
    # must call this routine for each direction you are tracing in, allows one to do Bm tracing independently of eachother
    global N
    r3 = np.zeros((N, 3))
    r4 = np.zeros((N, 3))  # preallocate for r3 and r4, will delete extras later
    r = r0  # sets our position to initial position
    flag = 1  # flag for stopping process based on distance from earth / earths core
    h = 0.5 # initial step size
    size = int(np.size(r1) / 3)  # length of r1 and r2 arrays, currently unused since we dont need to modify or flip them
    j = N - 1  # max index of r3 and r4
    i = 0  # counter that will end up storing the index of the final entry made in the r3 and r4 arrays
    while i < N - 1 and flag:  # loop for tracing, updates our result arrays every loop
        r3[i] = fld(r)  # updates field array
        r4[i] = r  # updates position array
        k1 = dir * unit(fld(r))
        k2 = dir * unit(fld(r + h * k1 / 2))
        k3 = dir * unit(fld(r + h * k2 / 2))
        k4 = dir * unit(fld(r + h * k3))
        dr1 = h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        # gives difference in r based on field there
        r = r + dr1  # updates r
        if math.sqrt(np.dot(r4[i], r4[i])) <= 0.5 or math.sqrt(np.dot(r4[i], r4[i])) >= 1000:
            flag = 0  # checks if new r is to close to origin or too far away, exits if thats the case
        i += 1
    while j > -1:  # as long as j is smaller than the max index of the r3 and r4 arrays
        if np.sqrt(np.dot(r4[j], r4[j])) < 0.01:  # Deletes if the mag is smaller than a certain value, takes out zeros
            r3 = np.delete(r3, [j], axis=0)
            r4 = np.delete(r4, [j], axis=0)
        j = j - 1
    l = 0  # Order reversal index
    if dir < 0:  # flips the order of the r3 and r4 arrays, requires that k = -1 initially or else it'll flip all of it and we get to net 0
        temp = np.empty([0, 3])  # stores value for swap
        while l <= i / 2:  # only goes up to half of the total length of the r3 and r4 arrays
            temp = np.copy(r3[i - 1 - l])
            r3[i - 1 - l] = np.copy(r3[l])
            r3[l] = np.copy(temp)
            temp = np.copy(r4[i - 1 - l])
            r4[i - 1 - l] = np.copy(r4[l])
            r4[l] = np.copy(temp)
            l += 1
        r3 = dir * r3  # reverses sign of field so field values are accurate for the tracing, since we traced in the oppsote direction
    if dir < 0:  # concatenation routine for if direction is reversed
        if len(r1) != 0:  # if r1 is not length 0, the first point is deleted so as to ensure its not counted twice in the
            # integration stuff. Could be better
            r1 = np.delete(r1, [0], axis=0)
            r2 = np.delete(r2, [0], axis=0)
        res1 = np.concatenate((r3, r1), axis=0)  # puts the arrays together in reverse order
        res2 = np.concatenate((r4, r2), axis=0)
    else:  # concatenation for forward direction
        if len(r1) != 0:
            agh = len(r1)
            r1 = np.delete(r1, [agh - 1], axis=0)  # same as first one, only that it deletes the last value
            r2 = np.delete(r2, [agh - 1], axis=0)
        res1 = np.concatenate((r1, r3), axis=0)  # puts the arrays together in forward order
        res2 = np.concatenate((r2, r4), axis=0)
    return res1, res2


def trace5(r0,fld,dir,r1 = np.empty([0,3]),r2= np.empty([0,3])): # uniform step size, same as trace 4 in every other way
    global N
    r3 = np.zeros((N, 3))
    r4 = np.zeros((N, 3))
    r = r0
    flag = 1
    i = 0
    while i < N - 1 and flag:
        r3[i] = fld(r)
        r4[i] = r
        h = 0.01
        k1 = dir * unit(fld(r))
        k2 = dir * unit(fld(r + h * k1 / 2))
        k3 = dir * unit(fld(r + h * k2 / 2))
        k4 = dir * unit(fld(r + h * k3))
        dr1 = h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        r = r + dr1
        if math.sqrt(np.dot(r4[i], r4[i])) <= 0.5 or math.sqrt(np.dot(r4[i], r4[i])) >= 1000:
            flag = 0
        i += 1
    l = 0
    j = N - 1
    while j > -1:
        if np.sqrt(np.dot(r4[j], r4[j])) < 0.1:
            r3 = np.delete(r3, [j], axis=0)
            r4 = np.delete(r4, [j], axis=0)
        j = j - 1
    if dir < 0:  # flips the order of the r1 and r2 arrays, requires that k = -1 initially or else it'll flip all of it and we get to net 0
        q = N - 1
        temp = np.empty([0, 3])
        while l <= i / 2:
            temp = np.copy(r3[i - 1 - l])
            r3[i - 1 - l] = np.copy(r3[l])
            r3[l] = np.copy(temp)
            temp = np.copy(r4[i - 1 - l])
            r4[i - 1 - l] = np.copy(r4[l])
            r4[l] = np.copy(temp)
            l += 1
        r3 = dir * r3
    if dir < 0:
        if len(r1) != 0:
            r1 = np.delete(r1,[0],axis = 0 )
            r2 = np.delete(r2, [0], axis=0)
        res1 = np.concatenate((r3, r1), axis=0)
        res2 = np.concatenate((r4, r2), axis=0)
    else:
        if len(r1) != 0:
            agh = len(r1)
            r1 = np.delete(r1, [agh - 1], axis=0)
            r2 = np.delete(r2, [agh - 1], axis=0)
        res1 = np.concatenate((r1, r3), axis=0)
        res2 = np.concatenate((r2, r4), axis=0)
    return res1, res2


def trace2(r0,fld):
    #Updated trace method using proper Runge-Kutta for generalized magnetic field eq, works better than the Euler and traces
    # back to a certain radius in both directions so that we can get the field line of an arbitrary point. It also gets
    # returns a r1 and r2 in order in one direction, albeing using a clunky method usingindexing
    # PARAMETERS
    # r0: 3D numpy vector, initial position we want included in the field line we are tracing
    # fld: field model of our choosing. The field model itself is a function that takes gsm position input and
    # spits out a vector
    # RETURNS:
    # r1 : Array of numpy vectors which are the field at each point along the line, indexed the same as r2
    # r2 : Array of numpy vectors whih are the position of points along the field line, indexed by i, same as r1
    # indexing of r1 and r2 is equivalent to distance along the field line
    global N
    r1 = np.zeros((N, 3))  # holds field strength values
    r2 = np.zeros((N, 3))  # holds points on field lines
    j = N -1
    i = 0
    k = -1
    while k < 2:
        r = r0
        flag = 1
        while i < N - 1 and flag:
            r1[i] = fld(r)
            r2[i] = r
            h = np.log((np.dot(r1[i], r1[i])) )* 0.001
            k1 = h * unit(fld(r))
            k2 = h * unit(fld(r + k1/2))
            k3 = h * unit(fld(r + k2/2))
            k4 = h * unit(fld(r + k3))
            r = r + k * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if math.sqrt(np.dot(r2[i], r2[i])) <= 0.5:
                flag = 0
            i += 1
        l = 0
        if k < 0:
            q = N - 1
            while l <= i / 2:
                r1[q] = r1[i - 1 - l]
                r1[i - 1 - l] = r1[l]
                r1[l] = r1[q]
                r2[q] = r2[i - 1 - l]
                r2[i - 1 - l] = r2[l]
                r2[l] = r2[q]
                l += 1
            r1[q] = [0, 0, 0]
            r2[q] = [0, 0, 0]
            r1 = k * r1
            i -= 1
        k += 2
    while j >= i:  # deletes extra 0s at end of the arrays
        r1 = np.delete(r1, [j], axis=0)
        r2 = np.delete(r2, [j], axis=0)
        j = j - 1
    return r1, r2



def tracediff(r,fld,dir,err,errmax,h):
    # accounts for direction to incriment along field lines
    # # PARAMETERS
    # r:  3D numpy vector, initial position we want included in the field line we are tracing
    # fld: field model of our choosing. The field model itself is a function that takes gsm position input and
    # dir: direcion we are moving along field line, which allows us to account for the direction without changing field
    # at all
    # err: current error, ser as an initial value, need for initial while check
    # errmax: maximum allowable error
    # h: current incriment value
    # RETURNS:
    # dr1 : dr from first runge kutta
    # dr2 : dr from second
    # h : new incriment value
    while err > errmax:
        k1 = dir * unit(fld(r))
        k2 = dir * unit(fld(r + h * k1 / 2))
        k3 = dir * unit(fld(r + h * k2 / 2))
        k4 = dir * unit(fld(r + h * k3))
        dr1 = h * (k1 + 2 * k2 + 2 * k3 + k4) / 6 # first runge kutta 4th order method
        k5 = dir * unit(fld(r))
        k6 = dir * unit(fld(r + h * k5 / 3))
        k7 = dir * unit(fld(r - h * k5 / 3 + h * k6))
        k8 = dir * unit(fld(r + h * k5 - h * k6 + h* k7))
        dr2 = h * (k5 + 3 * k6 + 3 * k7 + k8) / 8 # 2nd one
        diff = dr1 - dr2
        err = np.sqrt(np.dot(diff, diff)) #check them against eachother, and if too different, then we do a different thing
        if err > errmax:
            h = h / 2 # if we have too much error, we shrink h and do it again
        if err < errmax / 64:
            h = h * 2 # if error is very small, we can make h bigger for next incriment
    return dr1, dr2, h



def limcalc_gen_(r1,r2,fld,pAng):
    #Used to calclate  Bm magnitude and points along field line which correspond to these which are used in integration
    #magnitudes for use in time period calculation
    #PARAMETER:
    #r1 : 3d numpy array of field along the field line indexed by distance along the field line
    #RETURNS:
    # BmIn1 : The index along the field line of the lower limit of the integration
    # BmIn2 : The index along the field line of the upper limit of the integration
    # Bm : The field strength of the mirror point found using the standard
    # removed global pAng, have to call it with cuz need that included in each part of the calculation
    # need a better way to define limits, this is where the noice is coming from due to small error in this calc that compounds
    # since  there is a 1 - B(s)/ Bm term in denom,this is huge problem I've had since ever before switching to variable
    # step size. Can cut off further, but no really good way to get a certain
    o = 0
    BmIn1 = 0
    BmIn2 = 0 # initialize counter and 2 limit values
    mag = (np.linalg.norm(r1, axis = 1)) # gives magnitude
    mini = np.min(mag)
    miniindex = np.argmin(mag)
    Bm = mini / (np.sin(pAng) ** 2)
    j = k = 0
    while j == 0 or k == 0:
        if (Bm - mag[miniindex + o]) <= 0.01 * Bm and j == 0: #
            if mag[miniindex + o] > Bm:
                BmIn1 = miniindex + o - 1
            else:
                BmIn1 = miniindex + o
            j = 1
        if (Bm - mag[miniindex - o]) <= 0.01 * Bm and k == 0:
            if mag[miniindex - o] > Bm:
                BmIn2 = miniindex - o + 1
            else:
                BmIn2 = miniindex - o
            k = 1
        o += 1
    # trace back up the field line, BmIn1 for top,BmIn2 for bottom. INcreasing i is down the field line, so need to increase
    # Bmin2 by a few and decrease BmIn1 by a few, probably 2 or 3 with adaptive tracing, and trace back with small, constant
    # h to get necessary resolution for the integral
    # first delete a couple elements after /  before mirror points
    size = int(np.size(r1) / 3)
    r1 = np.delete(r1, slice(0,BmIn2),axis=0)
    r1 = np.delete(r1, slice(BmIn1 - BmIn2 +1, size-BmIn2),axis=0)
    r2 = np.delete(r2, slice(0,BmIn2), axis=0)
    r2 = np.delete(r2, slice(BmIn1 - BmIn2 + 1, size-BmIn2), axis=0)
    # delete point around BmIns and integrate down with a MUCH smaller step size
    # redo the deleted parts of the arrays with a much greater resolution
    # need to delete all points after mirror index points since the r2 and r1 arrats are unmodified
    r1, r2 = trace5test(r2[0],fld,-1,r1,r2)
    r1, r2 = trace5test(r2[int(np.size(r2)/3) - 1],fld,1,r1,r2) # tracing back down field lines to get back to BmIn points
    # next, gotta do same thing I did before to get new indeces of Bm points
    mag = (np.linalg.norm(r1, axis=1))  # gives magnitude
    mini = np.min(mag)
    miniindex = np.argmin(mag)
    Bm = mini / (np.sin(pAng) ** 2)
    j = k = 0
    while j == 0 or k == 0:
        if (Bm - mag[miniindex + o]) <= 0.0001 * Bm and j == 0:  #
            if mag[miniindex + o] > Bm:
                BmIn1 = miniindex + o - 1
            else:
                BmIn1 = miniindex + o
            j = 1
        if (Bm - mag[miniindex - o]) <= 0.0001 * Bm and k == 0:
            if mag[miniindex - o] > Bm:
                BmIn2 = miniindex - o + 1
            else:
                BmIn2 = miniindex - o
            k = 1
        o += 1
    return Bm, r1, r2,BmIn1,BmIn2


def integrand_gen(r1,Bm):
    # form of integrand in time period calculation
    # PARAMETERS:
    #r1 : 3d numpy array of field along the field line indexed by distance along the field line
    # Return
    # number, which corresponds to value of function to be integrated at a given point on the field line
    # Should be doing this iteratively and returning an array, can do index by index if necessary
    intarr = np.ones(np.size(r1))
    i = 0
    while i < np.size(r1) :
        intarr[i] = 1 / (np.sqrt(1 - (np.sqrt(np.dot(r1[i],r1[i])) / Bm)))
        i += 1
    return intarr


def lim(pAng):
    # look at latex doc for expl, this is for dipole only, since it was calculated using dipole field geometry only
    r = [1, 0, 0, 0, 0, 3 * np.sin(pAng) ** 4, -4 * np.sin(pAng) ** 4]
    roots1 = np.arcsin(np.sqrt(np.roots(r)))
    indexarr = (np.nonzero(np.imag(roots1)))
    roots2 = np.delete(roots1, indexarr)
    return roots2, np.pi - roots2


def integrand(t, pAng):
    return (np.sqrt(np.sin(t) ** 4 + 4 * np.cos(t) ** 2 * np.sin(t) ** 2)) / (np.sqrt(1 - (np.sqrt(3 * np.cos(t) ** 2 + 1) * np.sin(pAng) ** 2 / (np.sin(t) ** 6))))


def igrf_easy(r):
    # Gives IGRF field in geo coordinates, as thats how you've been doing it so far
    # PARAMETERS
    # r: 3D numpy vector corresponding to position in cartesian GSM coordinates
    # RETURN
    # field in cartesian coordinates
    newr,thet,phi = gp.sphcar(r[0],r[1],r[2],-1)
    tempfld = gp.igrf_geo(newr,thet,phi)  # hardcode what the field is here
    return gp.bspcar(thet,phi,tempfld[0],tempfld[1],tempfld[2])


def curvaturederiv(r1,r2): # need to fix, since you're not taking the curvature derivative, you're taking the derivative
    # of the radius of curvature along the field line
    size = int(np.size(r1) / 3)
    un1 = np.empty([size, 3])
    un2 = np.empty([size, 3])
    r2mag = np.linalg.norm(r2,axis=1)
    i = 0
    while i < size:
        un1[i] = unit(r1[i])
        i += 1
    grad,tr = np.gradient(un1)
    d1 = un1 * grad
    i = 0
    while i < size:
        un2[i] = unit(d1[i])
        i += 1
    grad,tr = np.gradient(un2)
    d2 = un2 * grad
    return d1,d2


def curvaturederiv2(r1): # uses basic derivative instead and fixes error that we took curvature derivative instead of finding
    # radius of curvature
    size = int(np.size(r1) / 3)
    un1 = np.empty([size, 3])
    un2 = np.empty([size, 3])
    i = 0
    while i < size:
        un1[i] = unit(r1[i])
        i += 1
    gradun1 = basicderiv(un1,0)
    k = un1 * gradun1
    Rc = 1 / k
    return Rc


def deriv_mag(r1):
    mag = np.linalg.norm(r1,axis=1)
    d1 = np.gradient(mag)
    d2 = np.gradient(d1)
    return d1, d2

def curvfinder(r1,r2,fld):
    # finds the radius of curvature at every point along the field line specified by r1 and r2 using method given
    # by Sasha which is apparently pretty fundamental
    # inputs
    # pretty self explanatory
    # outputs
    # Rc: radius of curvature array corresponding to each field point
    k
    Rc = 1 / norm(k)
    return Rc

def norm(vec):
    return np.sqrt(np.dot(vec,vec))


def grad(r1,r2,fld):
    # using method closer to functional form, we actually find the grad using this. At any given point, finds derivative
    # by taking small displacement in each direction, then averaging differences over displacements in each direction
    # should need position and choose h thats small enough to capture the detaul of the scenario
    # parameters:
    # r1: field array
    # r2: position array
    # return:
    # grad: gradient array of same size as r1 and r2 that gives gradient of points along r1
    r1mag = np.linalg.norm(r1,axis=1)
    size = int(np.size(r1)/3)
    gradient = np.empty([size,3])
    tempx = np.empty([1,3])
    tempy = np.empty([1,3])
    tempz = np.empty([1,3])
    r2temp1 = np.empty([1,3])
    r2temp2 = np.empty([1,3])
    h = 0.01 # up to change seeing how t# esting goes
    i = 0
    while i < size:
        mag = np.sqrt(np.dot(h * r2[i],h * r2[i]))
        r2temp1 = r2[i] + np.array([1,0,0]) * mag
        r2temp2 = r2[i] - np.array([1,0,0]) * mag
        tempx = ((norm(fld(r2temp1)) - norm(r1[i])) / mag + (norm(r1[i])-norm(fld(r2temp2))) / mag)/2
        r2temp1 = r2[i] + np.array([0,1,0]) * mag
        r2temp2 = r2[i] - np.array([0,1,0]) * mag
        tempy = ((norm(fld(r2temp1)) - norm(r1[i])) / mag + (norm(r1[i])-norm(fld(r2temp2))) / mag)/2
        r2temp1 = r2[i] + np.array([0,0,1]) * mag
        r2temp2 = r2[i] - np.array([0,0,1]) * mag
        tempz = ((norm(fld(r2temp1)) - norm(r1[i])) / mag + (norm(r1[i])-norm(fld(r2temp2))) / mag)/2
        gradient[i] = [tempx,tempy,tempz]
        i += 1
    return gradient