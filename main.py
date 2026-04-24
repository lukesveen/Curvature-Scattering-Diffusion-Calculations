import math
import numpy as np
import matplotlib.pyplot as plt
import geopack.geopack as gp
import scipy.integrate as sci
import datetime


# new idea: from derivative formula (bruh) calculating gradient constitutes calculating the partial derivative
# in each direction. To take partial, we vary the field in x,y,z directions by a small displacement, find difference and divide by
# that difference in disatance, not in field strength. When we integrate along ds , we also need to calculate the distance
# using field line positions only

Re = 6378137  # earth radius, meters
L = 1
B0x = 100 # boundary strength with stretched field lines, in nanotesla
sig = 0.15 # strength of the field perturbation
Lcs = 1
N = 15
pAng = 0.1
E = 1 # In MeV
v = 3e8 * np.sqrt(1 - (0.511 / E) ** 2)


#Analytical Dipole Bounce Time
"""

N = 3500

testpAng = np.linspace(0.1,np.pi/2 - 0.1,N)
Tarr = np.ones(N)
i = 0
tr = 1
while i < N:
    lim1, lim2 = lim(testpAng[i])
    lim1f = float(lim1[0])
    lim2f = float(lim2[0])
    Tarr[i], tr = sci.quad(integrand, lim1f, lim2f, args=(testpAng[i]))
    i = i + 1

artTarr = np.ones(N)
i = 0
tr = 1
while i < N:
    artTarr[i] = (1.3809 - 0.1851 * np.sin(testpAng[i]) ** 0.5 - 0.4559 * np.sin(testpAng[i]) ** 0.863 )
    i = i + 1

plt.plot(testpAng, 2 * Re * L * Tarr / v, 'red')
plt.plot(testpAng, artTarr / 10,'blue')


# numerical bounce time

t1 = datetime.datetime(2021, 3, 1, 12, 24, 45)  # hard code time here
t0 = datetime.datetime(1970, 1, 1)
ut = (t1 - t0).total_seconds()  # in unix time (seconds since Jan. 1, 1970)

# From string, need the package dateutil
# from dateutil import parser
# t1 = parser.parse('2001-01-02/03:04:05')
# ut = (t1-t0).total_seconds()
# print(ut)

# calculate dipole tilt angle at a given time in radians. Also calculates other geopack coeffs.
ps = gp.recalc(ut)

n = 25

r0 = [7,0,0]

r1,r2 = trace4test(r0, b_dip,1)
r1,r2 = trace4test(r0,b_dip,-1,r1,r2)

testpAng = np.linspace(0.1,np.pi/2 - 0.1,n)

i = 0
plotarr1 = np.zeros(n)
plotarr2 = np.zeros(n)
for pAng in testpAng:
    Bm,r1,r2,Blim1,Blim2 = limcalc_gen_(r1,r2,b_dip,pAng)
    size = Blim1 - Blim2
    intarr = integrand_gen(np.linalg.norm(r1,axis=1),Bm)
    #if i == 1000:
     #   plt.plot(intarr)
     #   end1 = (np.sqrt(np.dot(r1[Blim1],r1[Blim1])))
      # end2 = (np.sqrt(np.dot(r1[Blim2], r1[Blim2])))
    #if (i + 1) % 10 == 0:
     #   plt.plot(intarr)
    # set up arc length array
    p = 0
    size = np.size(r2, axis=0)
    s = np.ones(np.size(r2, axis=0))
    ds = np.ones(np.size(r2, axis=0) - 1)
    s[0] = 1
    while p < size - 1:
        s[p + 1] = s[p] + np.dot(r2[p + 1] - r2[p], r2[p + 1] - r2[p])
        ds[p] = np.dot(r2[p + 1] - r2[p], r2[p + 1] - r2[p])
        p += 1
    x = s[Blim2:Blim1+1]
    plotarr1[i] = sci.trapezoid(intarr)
    plotarr2[i] = np.trapz(intarr)
    i += 1

plt.plot(plotarr1)
plt.plot(plotarr2,linestyle = 'dashed', color='red')


plt.show()


#field line tracing

t1 = datetime.datetime(2021, 3, 1, 12, 24, 45)  # hard code time here
t0 = datetime.datetime(1970, 1, 1)
ut = (t1 - t0).total_seconds()  # in unix time (seconds since Jan. 1, 1970)

# From string, need the package dateutil
# from dateutil import parser
# t1 = parser.parse('2001-01-02/03:04:05')
# ut = (t1-t0).total_seconds()
# print(ut)

# calculate dipole tilt angle at a given time in radians. Also calculates other geopack coeffs.
ps = gp.recalc(ut)

# earth and plotting
fig,ax = plt.subplots()

ax.set_aspect('equal')

# plot of tracing stuff

thet = np.linspace(0.5, np.pi/2 - 0.1, 5)
for t in thet:
    r0 = np.array([np.cos(t),0,-np.sin(t)]) * 1
    r1,r2 = trace3(r0,igrf_easy)
    r3, r4 = trace4(r0,b_dip,1)
    r7,r8 = trace4(r0,b_dip,1,r3,r4)
    r5,r6 = trace3(r0,b_dipmod)
    plt.plot(r8[:, 0], r8[:, 2], color='blue')
    #plt.plot(r2[:, 0], r2[:, 2], color='red')
    #plt.plot(r6[:,0],r6[:,2], color='green')

#earth
t = np.linspace(0, np.pi*2, 50)
plt.plot(np.cos(t),np.sin(t))

plt.show()

"""

"""

r0 = [4,0,0]

r1,r2 = trace4test(r0, b_dip,1)
r1,r2 = trace4test(r0,b_dip,-1,r1,r2)

d1,d2 = curvaturederiv(r1,r2)

d1mag = np.linalg.norm(d1, axis = 1)

#r1,r2 = trace5(r0,b_dip,1)
#r1,r2 = trace5(r0,b_dip,-1,r1,r2)

#r3,r4 = trace4test(r0,b_dip,-1)
#r3,r4 = trace4test(r0,b_dip,1,r3,r4)

#plt.plot(r4[:, 0], r4[:, 2], linestyle = 'dashed', color='red')

#Bm, r3, r4 = limcalc_gen_(r3,r4,b_dip,pAng)

#plt.plot(r4[:, 0], r4[:, 2], linestyle = 'dashed', color='blue')

plt.plot(r2[:, 0], r2[:, 2], linestyle ='dashed',color='red')

#plt.plot(r6[:, 0], r6[:, 2], linestyle = 'dashed', color='orange')
#plt.scatter(r4[:, 0], r4[:, 2])
#plt.scatter(r6[:, 0], r6[:, 2])

#plt.plot(harr1,color = 'red')
#plt.plot(harr2,linestyle = 'dashed',color = 'blue')

#plt.plot(r2[:, 0], r2[:, 2], color='blue')

Bm,r1,r2,BmIn1,BmIn2= limcalc_gen_(r1,r2,b_dip,pAng)

print(r2[BmIn1])
print(r2[BmIn2])

plt.scatter(r2[:, 0], r2[:, 2])
#plt.scatter(r2[BmIn2,0],r2[BmIn2,2])
#plt.scatter(r2[BmIn1,0],r2[BmIn1,2])
#plt.plot(np.ones(50)*(0.54), np.linspace(-2,-2,50))

plt.show()

"""