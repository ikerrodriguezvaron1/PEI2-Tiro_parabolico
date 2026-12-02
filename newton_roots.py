def my_derivative(f,x):

    h = 1e-3

    return (f(x+h) - f(x-h)) / (2*h)

def my_newton (f,dfdx,x0):
    n_iter = 0
    x = x0; dx = 1
    
    while abs(dx) > 1e-10 and n_iter < 100:
        dx = -f(x) / my_derivative (f, x)
        x = x + dx
        print ("x = ",x,"dx = ",dx)
        n_iter += 1
    
    return x,dx

a = lambda x: x**3-x-2
b = lambda x: 3*x**2-1

respuesta = my_newton(a, b, 1)

print (respuesta)