from __future__ import annotations
#  @file
#  @author Christian Diddens
#  @author Duarte Rocha
#  @author Maxim de Wildt
#
#  @section LICENSE
#
#  pyoomph - a multi-physics finite element framework based on oomph-lib and GiNaC
#  Copyright (C) 2021-2026  Christian Diddens, Duarte Rocha & Maxim de Wildt
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
#  The main author may be contacted at c.diddens@utwente.nl
#
# ========================================================================
 
from .._deprecation import deprecated_kwargs as _deprecated_kwargs
from ..expressions.generic import subexpression
import math
from .cb import *
from .coordsys import BaseCoordinateSystem,AxisymmetricCoordinateSystem,CartesianCoordinateSystem,AxisymmetryBreakingCoordinateSystem
from ..typings import *
from .generic import matrix,ExpressionOrNum,Expression, scale_factor

# Calling this object after creating takes a symmetric tensor T as argument
# It's call will return a matrix R and a diagonal matrix D so that
#   T=matproduct(R,matproduct(D,transpose(R)))
# i.e. T=R*D*R^t
# If you use dimensions, you must set the scale of the tensor entries as 'scale' argument.
# This scale will be in D, whereas R does not have any physical dimensions
class DiagonalizeSymmetricTensor(CustomMultiReturnExpression):
    @_deprecated_kwargs(coordinate_system="coordsys")
    def __init__(self,coordsys:BaseCoordinateSystem,dim:int,scale:ExpressionOrNum | str=1,fill_to_max_vector_dim:bool=True,use_FD:bool | float=False,degeneracy_epsilon:float=1e-12) -> None:
        super().__init__()
        # eval() below is plain arithmetic and numpy calls, so its exact second derivatives
        # come out of running it on HyperDual numbers - no hand-written Hessian, and it
        # agrees with this class's own analytic Jacobian to machine precision.
        self.second_derivative_mode = "ad"
        # Eigenvalues closer together than this (relative to the size of the tensor) are treated as
        # degenerate. It replaces a hardcoded test on the off-diagonal entry alone, which decided the
        # wrong thing: what makes the eigenvectors ill-conditioned is a small eigenvalue GAP, and the
        # gap can be tiny with a large off-diagonal entry or huge with a zero one.
        self.degeneracy_epsilon=degeneracy_epsilon
        if isinstance(coordsys,AxisymmetricCoordinateSystem):
            if isinstance(coordsys,AxisymmetryBreakingCoordinateSystem):
                raise RuntimeError("Not implemented for this coordinate system: "+str(coordsys))
            self.axisymmetric=True
        elif isinstance(coordsys,CartesianCoordinateSystem):
            self.axisymmetric=False
        else:
            raise RuntimeError("Not implemented for this coordinate system: "+str(coordsys))
    
        self.dim=dim
        if self.dim!=2:
            raise RuntimeError("Currently only implemented for 2 dimensional tensors")        
        if isinstance(scale,str):
            scale=scale_factor(scale)
        self.scale=scale
        self.fill_to_max_vector_dim=fill_to_max_vector_dim # Fill to 3x3 [Filled with 0] or keep it at dim x dim ?
        self.use_FD=use_FD
        self.FD_epsilon=1e-8
        if isinstance(self.use_FD,float):
            self.FD_epsilon=self.use_FD

    # Input arguments, i.e. the tensor, to scalar list
    def process_args_to_scalar_list(self,*args: ExpressionOrNum)->list[ExpressionOrNum]:
        assert len(args)==1
        M=args[0]
        assert isinstance(M,Expression)
        if not self.axisymmetric:
            if self.dim==2:
                return [M[0,0]/self.scale,M[0,1]/self.scale,M[1,1]/self.scale] # Nondimensional relevant matrix entries 
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            return [M[0,0]/self.scale,M[0,1]/self.scale,M[1,1]/self.scale, M[2,2]/self.scale]
        

    # How many scalar values will be returned. You can also check the number of scalar input values here
    def get_num_returned_scalars(self,nargs:int)->int:
        if not self.axisymmetric:
            if self.dim==2:
                if nargs!=3:
                    raise RuntimeError("Expected 3 input arguments!")
                return 6
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            return 7


    # Evaluate the function. Depending on the case, we will call a specific routine
    def eval(self,flag:int,arg_list:NPFloatArray,result_list:NPFloatArray,derivative_matrix:NPFloatArray):
        if not self.axisymmetric:
            if self.dim==2:
                self.eval_2d_cartesian(flag,arg_list,result_list,derivative_matrix) # Call the Python eval for 2d Cartesian
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            self.eval_axisymmetric(flag,arg_list,result_list,derivative_matrix)
        
    # Get the C code
    def generate_c_code(self) -> str:
        if not self.axisymmetric:
            if self.dim==2:
                return self.generate_c_code_2d_cartesian() # Generate the C code for 2d Cartesian
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            return self.generate_c_code_axisymmetric()

    # Convert the scalar result list back to matrices
    def process_result_list_to_results(self, result_list: list[Expression]) -> tuple[ExpressionOrNum,...]:
        if not self.axisymmetric:
            if self.dim==2:
                # Rebuild matrices, also apply the scale again on the diagonal matrix
                R=matrix([[result_list[0],result_list[1]],[result_list[2],result_list[3]]],fill_to_max_vector_dim=self.fill_to_max_vector_dim)
                D=matrix([[result_list[4]*self.scale,0],[0,result_list[5]*self.scale]],fill_to_max_vector_dim=self.fill_to_max_vector_dim)
                return R,D
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            R=matrix([[result_list[0],result_list[1],0],[result_list[2],result_list[3],0],[0,0,1]],fill_to_max_vector_dim=self.fill_to_max_vector_dim)
            D=matrix([[result_list[4]*self.scale,0,0],[0,result_list[5]*self.scale,0],[0,0,result_list[6]*self.scale]],fill_to_max_vector_dim=self.fill_to_max_vector_dim)
            return R,D
        
    # 2d Cartesian case, evaluation and Jacobian
    # The eigendecomposition of the in-plane 2x2 block, shared by both coordinate systems.
    #
    # For M=[[a,b],[b,d]] write the half-difference D2=(a-d)/2 and the half-gap r=sqrt(D2^2+b^2), so
    # the eigenvalues are T/2 +- r. The eigenvector of the larger one can be written either as
    # (r+D2, b) or as (b, r-D2); the two are parallel, since b^2=(r+D2)(r-D2), but their squared
    # norms are 2r(r+D2) and 2r(r-D2), so whichever carries |D2| with a PLUS sign has norm bounded
    # below by 2r^2 and is well conditioned whenever the eigenvalues are distinct at all.
    #
    # Choosing between them by the sign of D2 is what this used to get wrong. The old code instead
    # tested |b| against an absolute 1e-15 and, in that branch, reported EVERY derivative of R as
    # zero. The true value is finite and nonzero - d(R)/d(b) is of order 1/(a-d) - so the Jacobian
    # was silently wrong on the whole set b=0, a!=d. That set is not exotic: it is every symmetry
    # line (where the off-diagonal component vanishes by symmetry while the normal components
    # differ) and every purely extensional flow.
    #
    # A branch cut cannot be removed altogether - an eigenvector field around a degeneracy has a
    # topological obstruction - but it can be moved. Selecting on sign(D2) puts it on D2=0 with b<0
    # and leaves b=0 smooth, which is the case that actually occurs. Across the cut R's first column
    # changes sign; C=R*D*R^t and the B/Omega decomposition built from R are invariant to that, so
    # nothing downstream sees it.
    #
    # Genuine degeneracy, r=0, is different in kind: the eigenvectors really are undefined and no
    # derivative exists. There the identity is returned with a zeroed Jacobian, which is an honest
    # approximation rather than a wrong one. Callers that need a smooth function of the tensor near
    # r=0 - the conformation tensor exp(Psi) at rest, say - must not route it through this class at
    # all; see SymmetricMatrixExponential.
    def _diagonalize_2x2(self, a: float, b: float, d: float, flag: int):
        T = a + d
        D2 = 0.5 * (a - d)
        r = numpy.sqrt(D2 * D2 + b * b)
        if r <= self.degeneracy_epsilon * (1.0 + 0.5 * abs(T)):
            return 1.0, 0.0, 0.5 * T, 0.5 * T, numpy.zeros((6, 3))

        dr = (D2 / (2 * r), b / r, -D2 / (2 * r))        # d(r)/d(a), d(r)/d(b), d(r)/d(d)
        if D2 >= 0.0:
            w1, w2 = r + D2, b
            dw1 = (dr[0] + 0.5, dr[1], dr[2] - 0.5)
            dw2 = (0.0, 1.0, 0.0)
        else:
            w1, w2 = b, r - D2
            dw1 = (0.0, 1.0, 0.0)
            dw2 = (dr[0] - 0.5, dr[1], dr[2] + 0.5)
        n = numpy.sqrt(w1 * w1 + w2 * w2)
        v1, v2 = w1 / n, w2 / n

        J = numpy.zeros((6, 3))
        if flag:
            for k in range(3):
                dn = (w1 * dw1[k] + w2 * dw2[k]) / n
                dv1 = (dw1[k] - v1 * dn) / n
                dv2 = (dw2[k] - v2 * dn) / n
                J[0, k], J[1, k], J[2, k], J[3, k] = dv1, -dv2, dv2, dv1
            J[4, :] = (0.5 + dr[0], dr[1], 0.5 + dr[2])
            J[5, :] = (0.5 - dr[0], -dr[1], 0.5 - dr[2])
        return v1, v2, 0.5 * T + r, 0.5 * T - r, J

    # The C form of _diagonalize_2x2. Fills v1, v2, Lp, Lm and, if flag, the 6x3 block dR[i][j]
    # holding d(result i)/d(arg j) for the six in-plane results.
    _C_DIAGONALIZE_2X2 = r"""
  const double T = a + d;
  const double D2 = 0.5*(a - d);
  const double r = sqrt(D2*D2 + b*b);
  double v1, v2, Lp, Lm;
  double dR[6][3];
  for (unsigned i=0; i<6; i++) for (unsigned j=0; j<3; j++) dR[i][j]=0.0;
  if (r <= DEGENERACY_EPSILON*(1.0 + 0.5*fabs(T)))
  {
     v1 = 1.0; v2 = 0.0; Lp = 0.5*T; Lm = 0.5*T;
  }
  else
  {
     const double dr[3] = { D2/(2.0*r), b/r, -D2/(2.0*r) };
     double w1, w2, dw1[3], dw2[3];
     if (D2 >= 0.0)
     {
        w1 = r + D2; w2 = b;
        dw1[0] = dr[0] + 0.5; dw1[1] = dr[1]; dw1[2] = dr[2] - 0.5;
        dw2[0] = 0.0;         dw2[1] = 1.0;   dw2[2] = 0.0;
     }
     else
     {
        w1 = b; w2 = r - D2;
        dw1[0] = 0.0;         dw1[1] = 1.0;   dw1[2] = 0.0;
        dw2[0] = dr[0] - 0.5; dw2[1] = dr[1]; dw2[2] = dr[2] + 0.5;
     }
     const double n = sqrt(w1*w1 + w2*w2);
     v1 = w1/n; v2 = w2/n;
     Lp = 0.5*T + r; Lm = 0.5*T - r;
     if (flag)
     {
        for (unsigned k=0; k<3; k++)
        {
           const double dn = (w1*dw1[k] + w2*dw2[k])/n;
           const double dv1 = (dw1[k] - v1*dn)/n;
           const double dv2 = (dw2[k] - v2*dn)/n;
           dR[0][k] = dv1; dR[1][k] = -dv2; dR[2][k] = dv2; dR[3][k] = dv1;
        }
        dR[4][0] = 0.5 + dr[0]; dR[4][1] =  dr[1]; dR[4][2] = 0.5 + dr[2];
        dR[5][0] = 0.5 - dr[0]; dR[5][1] = -dr[1]; dR[5][2] = 0.5 - dr[2];
     }
  }
"""

    # 2d Cartesian case, evaluation and Jacobian
    def eval_2d_cartesian(self,flag:int,arg_list:NPFloatArray,result_list:NPFloatArray,derivative_matrix:NPFloatArray):
        v1, v2, Lp, Lm, J = self._diagonalize_2x2(arg_list[0], arg_list[1], arg_list[2], flag)
        # R = [v+ | v-] with v- perpendicular to v+, i.e. a proper rotation with det=1.
        result_list[:] = numpy.array([v1, -v2, v2, v1, Lp, Lm])[:]
        if flag:
            if self.use_FD:
                self.fill_python_derivatives_by_FD(arg_list,result_list,derivative_matrix,self.FD_epsilon)
            else:
                derivative_matrix[:, :] = J[:, :]

    def generate_c_code_2d_cartesian(self) -> str:
        ccode = """
// 2d Cartesian version of DiagonalizeSymmetricTensor
const double a=arg_list[0];
const double b=arg_list[1];
const double d=arg_list[2];
#define DEGENERACY_EPSILON """ + str(self.degeneracy_epsilon) + """
""" + self._C_DIAGONALIZE_2X2 + """
result_list[0]=v1;
result_list[1]=-v2;
result_list[2]=v2;
result_list[3]=v1;
result_list[4]=Lp;
result_list[5]=Lm;
"""
        if self.use_FD:
            ccode += """
FILL_MULTI_RET_JACOBIAN_BY_FD(""" + str(self.FD_epsilon) + """)
"""
        else:
            ccode += """
if (flag)
{
   for (unsigned i=0; i<6; i++) for (unsigned j=0; j<3; j++) derivative_matrix[i*3+j]=dR[i][j];
}
"""
        return ccode + "#undef DEGENERACY_EPSILON\n"

# Axisymmetric case, evaluation and Jacobian
    def eval_axisymmetric(self,flag:int,arg_list:NPFloatArray,result_list:NPFloatArray,derivative_matrix:NPFloatArray):
        # The azimuthal direction is an eigendirection already, so M33 is passed straight through and
        # only the in-plane block is diagonalized. Note this used to use the opposite sign convention
        # for R from the 2d Cartesian branch; both now return the same proper rotation.
        v1, v2, Lp, Lm, J = self._diagonalize_2x2(arg_list[0], arg_list[1], arg_list[2], flag)
        result_list[:] = numpy.array([v1, -v2, v2, v1, Lp, Lm, arg_list[3]])[:]
        if flag:
            if self.use_FD:
                self.fill_python_derivatives_by_FD(arg_list,result_list,derivative_matrix,self.FD_epsilon)
            else:
                derivative_matrix[:, :] = 0.0
                derivative_matrix[:6, :3] = J[:, :]
                derivative_matrix[6, 3] = 1.0

    def generate_c_code_axisymmetric(self) -> str:
        ccode = """
// Axisymmetric version of DiagonalizeSymmetricTensor
const double a=arg_list[0];
const double b=arg_list[1];
const double d=arg_list[2];
const double M33=arg_list[3];
#define DEGENERACY_EPSILON """ + str(self.degeneracy_epsilon) + """
""" + self._C_DIAGONALIZE_2X2 + """
result_list[0]=v1;
result_list[1]=-v2;
result_list[2]=v2;
result_list[3]=v1;
result_list[4]=Lp;
result_list[5]=Lm;
result_list[6]=M33;
"""
        if self.use_FD:
            ccode += """
FILL_MULTI_RET_JACOBIAN_BY_FD(""" + str(self.FD_epsilon) + """)
"""
        else:
            ccode += """
if (flag)
{
   for (unsigned i=0; i<7; i++) for (unsigned j=0; j<4; j++) derivative_matrix[i*4+j]=0.0;
   for (unsigned i=0; i<6; i++) for (unsigned j=0; j<3; j++) derivative_matrix[i*4+j]=dR[i][j];
   derivative_matrix[6*4+3]=1.0;
}
"""
        return ccode + "#undef DEGENERACY_EPSILON\n"

class LogConfTensorDecompositionCartesian2d(CustomMultiReturnExpression):
    def __init__(self,epsilon=1e-7,use_subexpression:bool=True) -> None:
        super().__init__()
        # eval() below is plain arithmetic and numpy calls, so its exact second derivatives
        # come out of running it on HyperDual numbers - no hand-written Hessian, and it
        # agrees with this class's own analytic Jacobian to machine precision.
        self.second_derivative_mode = "ad"
        self.epsilon=epsilon
        self.use_subexpression=use_subexpression
    
    # Take the args R, grad(u) and ev and assemple it to a list
    def process_args_to_scalar_list(self, *args: "ExpressionOrNum") -> list["ExpressionOrNum"]:
        R=args[0]
        gradu=args[1]
        ev=args[2]
        assert isinstance(R,Expression) and isinstance(gradu,Expression) and isinstance(ev,Expression)
        return [R[0,0],R[0,1],R[1,0],R[1,1],gradu[0,0],gradu[0,1],gradu[1,0],gradu[1,1],ev[0,0],ev[1,1]]
    
    # To the calculations in python, including the derivatives
    def eval(self, flag: int, arg_list: NPFloatArray, result_list: NPFloatArray, derivative_matrix: NPFloatArray) -> None:
        R=numpy.array([[arg_list[0],arg_list[1]],[arg_list[2],arg_list[3]]])
        gradU=numpy.array([[arg_list[4],arg_list[5]],[arg_list[6],arg_list[7]]])
        ev0=arg_list[8]
        ev1=arg_list[9]        
        divisor=ev1-ev0
        if abs(divisor)<self.epsilon:
            B=(gradU+numpy.transpose(gradU))/2
            Omega=numpy.zeros((2,2),dtype=numpy.float64)
            if flag:
                derivative_matrix.fill(0.0)
                derivative_matrix[0,4] = 1.0
                derivative_matrix[1,5] = 1.0/2.0
                derivative_matrix[1,6] = 1.0/2.0
                derivative_matrix[2,5] = 1.0/2.0
                derivative_matrix[2,6] = 1.0/2.0
                derivative_matrix[3,7] = 1.0
        else:
            m=numpy.matmul(numpy.matmul(numpy.transpose(R),gradU),R)
            omega_val=(ev1*m[0,1]+ev0*m[1,0])/divisor
            B=numpy.matmul(numpy.matmul(R,numpy.array([[m[0,0],0],[0,m[1,1]]])),numpy.transpose(R))   
            Omega=numpy.matmul(numpy.matmul(R,numpy.array([[0,omega_val],[-omega_val,0]])),numpy.transpose(R))      
            if flag:
                x0 = R[0,0]**2
                x1 = R[1,0]*gradU[0,1]
                x2 = R[1,0]*gradU[1,0]
                x3 = R[0,0]*gradU[0,0]
                x4 = x1 + x2 + 2*x3
                x5 = x2 + x3
                x6 = R[0,0]*gradU[0,1]
                x7 = R[1,0]*gradU[1,1]
                x8 = x6 + x7
                x9 = R[0,0]*x5 + R[1,0]*x8
                x10 = R[0,0]*x9
                x11 = R[0,1]**2
                x12 = R[1,1]*gradU[0,1]
                x13 = R[1,1]*gradU[1,0]
                x14 = R[0,1]*gradU[0,0]
                x15 = x12 + x13 + 2*x14
                x16 = x13 + x14
                x17 = R[0,1]*gradU[0,1]
                x18 = R[1,1]*gradU[1,1]
                x19 = x17 + x18
                x20 = R[0,1]*x16 + R[1,1]*x19
                x21 = R[0,1]*x20
                x22 = R[0,0]*gradU[1,0]
                x23 = x22 + x6 + 2*x7
                x24 = R[0,1]*gradU[1,0]
                x25 = x17 + 2*x18 + x24
                x26 = R[0,0]**3*R[1,0] + R[0,1]**3*R[1,1]
                x27 = R[1,0]**2
                x28 = R[1,1]**2
                x29 = x0*x27 + x11*x28
                x30 = R[0,0]*R[1,0]
                x31 = R[1,0]*x9
                x32 = x30*x4 + x31
                x33 = R[0,1]*R[1,1]
                x34 = R[1,1]*x20
                x35 = x15*x33 + x34
                x36 = x10 + x23*x30
                x37 = x21 + x25*x33
                x38 = R[0,0]*R[1,0]**3 + R[0,1]*R[1,1]**3
                x39 = R[0,0]*R[1,1]
                x40 = -ev0 + ev1
                x41 = 1/x40
                x42 = x41*(ev0*x16 + ev1*(x12 + x14))
                x43 = R[0,1]*R[1,0]
                x44 = R[0,0]*x16 + R[1,0]*x19
                x45 = R[0,1]*x5 + R[1,1]*x8
                x46 = ev0*x44 + ev1*x45
                x47 = x41*x46
                x48 = R[1,1]*x47 + x39*x42 - x42*x43
                x49 = ev0*(x1 + x3) + ev1*x5
                x50 = -R[0,0]*R[1,1]*x41*x49 + R[1,0]*x47 + x41*x43*x49
                x51 = ev0*x19 + ev1*(x18 + x24)
                x52 = -R[0,0]*R[1,1]*x41*x51 + R[0,1]*x47 + x41*x43*x51
                x53 = x41*(ev0*(x22 + x7) + ev1*x8)
                x54 = R[0,0]*x47 + x39*x53 - x43*x53
                x55 = R[0,0]*R[0,1]
                x56 = x41*(ev0*x55 + ev1*x55)
                x57 = x39*x56 - x43*x56
                x58 = x41*(ev0*x43 + ev1*x39)
                x59 = x39*x58 - x43*x58
                x60 = x41*(ev0*x39 + ev1*x43)
                x61 = x39*x60 - x43*x60
                x62 = R[1,0]*R[1,1]
                x63 = x41*(ev0*x62 + ev1*x62)
                x64 = x39*x63 - x43*x63
                x65 = x41*x44
                x66 = x46/x40**2
                x67 = x39*x66
                x68 = x43*x66
                x69 = x39*x65 - x43*x65 + x67 - x68
                x70 = x41*x45
                x71 = x39*x70 - x43*x70 - x67 + x68
                #Jacobian entries:
                derivative_matrix.fill(0.0)
                derivative_matrix[0,0] = x0*x4 + 2*x10
                derivative_matrix[0,1] = x11*x15 + 2*x21
                derivative_matrix[0,2] = x0*x23
                derivative_matrix[0,3] = x11*x25
                derivative_matrix[0,4] = R[0,0]**4 + R[0,1]**4
                derivative_matrix[0,5] = x26
                derivative_matrix[0,6] = x26
                derivative_matrix[0,7] = x29
                derivative_matrix[1,0] = x32
                derivative_matrix[1,1] = x35
                derivative_matrix[1,2] = x36
                derivative_matrix[1,3] = x37
                derivative_matrix[1,4] = x26
                derivative_matrix[1,5] = x29
                derivative_matrix[1,6] = x29
                derivative_matrix[1,7] = x38
                derivative_matrix[2,0] = x32
                derivative_matrix[2,1] = x35
                derivative_matrix[2,2] = x36
                derivative_matrix[2,3] = x37
                derivative_matrix[2,4] = x26
                derivative_matrix[2,5] = x29
                derivative_matrix[2,6] = x29
                derivative_matrix[2,7] = x38
                derivative_matrix[3,0] = x27*x4
                derivative_matrix[3,1] = x15*x28
                derivative_matrix[3,2] = x23*x27 + 2*x31
                derivative_matrix[3,3] = x25*x28 + 2*x34
                derivative_matrix[3,4] = x29
                derivative_matrix[3,5] = x38
                derivative_matrix[3,6] = x38
                derivative_matrix[3,7] = R[1,0]**4 + R[1,1]**4
                derivative_matrix[4,0] = x48
                derivative_matrix[4,1] = -x50
                derivative_matrix[4,2] = -x52
                derivative_matrix[4,3] = x54
                derivative_matrix[4,4] = x57
                derivative_matrix[4,5] = x59
                derivative_matrix[4,6] = x61
                derivative_matrix[4,7] = x64
                derivative_matrix[4,8] = x69
                derivative_matrix[4,9] = x71
                derivative_matrix[5,0] = -x48
                derivative_matrix[5,1] = x50
                derivative_matrix[5,2] = x52
                derivative_matrix[5,3] = -x54
                derivative_matrix[5,4] = -x57
                derivative_matrix[5,5] = -x59
                derivative_matrix[5,6] = -x61
                derivative_matrix[5,7] = -x64
                derivative_matrix[5,8] = -x69
                derivative_matrix[5,9] = -x71

        result_list[0]=B[0,0]
        result_list[1]=B[0,1]
        result_list[2]=B[1,0]
        result_list[3]=B[1,1]
        result_list[4]=Omega[0,1]
        result_list[5]=Omega[1,0]


    # Do the calculations in C, including the derivatives
    def generate_c_code(self) -> str:
        return """
const double R00=arg_list[0];
const double R01=arg_list[1];
const double R10=arg_list[2];
const double R11=arg_list[3];
const double gradU00=arg_list[4];
const double gradU01=arg_list[5];
const double gradU10=arg_list[6];
const double gradU11=arg_list[7];
const double ev0=arg_list[8];
const double ev1=arg_list[9];

const unsigned nargs_fixed=10;
const unsigned nret_fixed=6;

double B00,B01,B10,B11,Omega01,Omega10;

const double divisor=ev1-ev0;
if (fabs(divisor)<"""+str(self.epsilon)+""")
{
   B00=gradU00;
   B10=B01=gradU01/2.0 + gradU10/2.0;   
   B11=gradU11;
   Omega01=Omega10=0.0;
   if (flag)
   {
       for (unsigned int i=0;i<nargs_fixed*nret;i++) derivative_matrix[i]=0.0;
       derivative_matrix[0*nargs_fixed+4] = derivative_matrix[3*nargs_fixed+7] =1.0;
       derivative_matrix[1*nargs_fixed+5] = derivative_matrix[1*nargs_fixed+6] = derivative_matrix[2*nargs_fixed+5] = derivative_matrix[2*nargs_fixed+6] =1.0/2.0;           
   }
}
else
{
   const double _temp1=R00*gradU01 + R10*gradU11;
   const double _temp2=R01*gradU00 + R11*gradU10;
   const double _temp3=R01*gradU01 + R11*gradU11;
   const double _temp4=R00*gradU00 + R10*gradU10;
	const double m00=R00*_temp4 + R10*_temp1;
	const double m01=R01*_temp4 + R11*_temp1;
	const double m10=R00*_temp2 + R10*_temp3;
	const double m11=R01*_temp2 + R11*_temp3;
   double omega_val=(ev1*m01+ev0*m10)/divisor;
   B00=R00*R00*(R00*_temp4 + R10*_temp1) + R01*R01*(R01*_temp2 + R11*_temp3);
	B01=R00*R10*(R00*_temp4 + R10*_temp1) + R01*R11*(R01*_temp2 + R11*_temp3);
	B10=R00*R10*(R00*_temp4 + R10*_temp1) + R01*R11*(R01*_temp2 + R11*_temp3);
	B11=R10*R10*(R00*_temp4 + R10*_temp1) + R11*R11*(R01*_temp2 + R11*_temp3);

	Omega01= R00*R11*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1) - R01*R10*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1);
	Omega10= -R00*R11*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1) + R01*R10*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1);

   if (flag)
   {
       const double x0 = R00*R00;
       const double x1 = R10*gradU01;
       const double x2 = R10*gradU10;
       const double x3 = R00*gradU00;
       const double x4 = x1 + x2 + 2*x3;
       const double x5 = x2 + x3;
       const double x6 = R00*gradU01;
       const double x7 = R10*gradU11;
       const double x8 = x6 + x7;
       const double x9 = R00*x5 + R10*x8;
       const double x10 = R00*x9;
       const double x11 = R01*R01;
       const double x12 = R11*gradU01;
       const double x13 = R11*gradU10;
       const double x14 = R01*gradU00;
       const double x15 = x12 + x13 + 2*x14;
       const double x16 = x13 + x14;
       const double x17 = R01*gradU01;
       const double x18 = R11*gradU11;
       const double x19 = x17 + x18;
       const double x20 = R01*x16 + R11*x19;
       const double x21 = R01*x20;
       const double x22 = R00*gradU10;
       const double x23 = x22 + x6 + 2*x7;
       const double x24 = R01*gradU10;
       const double x25 = x17 + 2*x18 + x24;
       const double x26 = pow(R00,3)*R10 + pow(R01,3)*R11;
       const double x27 = R10*R10;
       const double x28 = R11*R11;
       const double x29 = x0*x27 + x11*x28;
       const double x30 = R00*R10;
       const double x31 = R10*x9;
       const double x32 = x30*x4 + x31;
       const double x33 = R01*R11;
       const double x34 = R11*x20;
       const double x35 = x15*x33 + x34;
       const double x36 = x10 + x23*x30;
       const double x37 = x21 + x25*x33;
       const double x38 = R00*pow(R10,3) + R01*pow(R11,3);
       const double x39 = R00*R11;
       const double x40 = -ev0 + ev1;
       const double x41 = 1.0/x40;
       const double x42 = x41*(ev0*x16 + ev1*(x12 + x14));
       const double x43 = R01*R10;
       const double x44 = R00*x16 + R10*x19;
       const double x45 = R01*x5 + R11*x8;
       const double x46 = ev0*x44 + ev1*x45;
       const double x47 = x41*x46;
       const double x48 = R11*x47 + x39*x42 - x42*x43;
       const double x49 = ev0*(x1 + x3) + ev1*x5;
       const double x50 = -R00*R11*x41*x49 + R10*x47 + x41*x43*x49;
       const double x51 = ev0*x19 + ev1*(x18 + x24);
       const double x52 = -R00*R11*x41*x51 + R01*x47 + x41*x43*x51;
       const double x53 = x41*(ev0*(x22 + x7) + ev1*x8);
       const double x54 = R00*x47 + x39*x53 - x43*x53;
       const double x55 = R00*R01;
       const double x56 = x41*(ev0*x55 + ev1*x55);
       const double x57 = x39*x56 - x43*x56;
       const double x58 = x41*(ev0*x43 + ev1*x39);
       const double x59 = x39*x58 - x43*x58;
       const double x60 = x41*(ev0*x39 + ev1*x43);
       const double x61 = x39*x60 - x43*x60;
       const double x62 = R10*R11;
       const double x63 = x41*(ev0*x62 + ev1*x62);
       const double x64 = x39*x63 - x43*x63;
       const double x65 = x41*x44;
       const double x66 = x46/pow(x40,2);
       const double x67 = x39*x66;
       const double x68 = x43*x66;
       const double x69 = x39*x65 - x43*x65 + x67 - x68;
       const double x70 = x41*x45;
       const double x71 = x39*x70 - x43*x70 - x67 + x68;
       
       //Jacobian entries:       
       derivative_matrix[0*nargs_fixed+0] = x0*x4 + 2*x10;
       derivative_matrix[0*nargs_fixed+1] = x11*x15 + 2*x21;
       derivative_matrix[0*nargs_fixed+2] = x0*x23;
       derivative_matrix[0*nargs_fixed+3] = x11*x25;
       derivative_matrix[0*nargs_fixed+4] = pow(R00,4) + pow(R01,4);
       derivative_matrix[0*nargs_fixed+5] = x26;
       derivative_matrix[0*nargs_fixed+6] = x26;
       derivative_matrix[0*nargs_fixed+7] = x29;
       derivative_matrix[0*nargs_fixed+8] = 0.0;
       derivative_matrix[0*nargs_fixed+9] = 0.0;
       derivative_matrix[1*nargs_fixed+0] = x32;
       derivative_matrix[1*nargs_fixed+1] = x35;
       derivative_matrix[1*nargs_fixed+2] = x36;
       derivative_matrix[1*nargs_fixed+3] = x37;
       derivative_matrix[1*nargs_fixed+4] = x26;
       derivative_matrix[1*nargs_fixed+5] = x29;
       derivative_matrix[1*nargs_fixed+6] = x29;
       derivative_matrix[1*nargs_fixed+7] = x38;
       derivative_matrix[1*nargs_fixed+8] = 0.0;
       derivative_matrix[1*nargs_fixed+9] = 0.0;
       derivative_matrix[2*nargs_fixed+0] = x32;
       derivative_matrix[2*nargs_fixed+1] = x35;
       derivative_matrix[2*nargs_fixed+2] = x36;
       derivative_matrix[2*nargs_fixed+3] = x37;
       derivative_matrix[2*nargs_fixed+4] = x26;
       derivative_matrix[2*nargs_fixed+5] = x29;
       derivative_matrix[2*nargs_fixed+6] = x29;
       derivative_matrix[2*nargs_fixed+7] = x38;
       derivative_matrix[2*nargs_fixed+8] = 0.0;
       derivative_matrix[2*nargs_fixed+9] = 0.0;
       derivative_matrix[3*nargs_fixed+0] = x27*x4;
       derivative_matrix[3*nargs_fixed+1] = x15*x28;
       derivative_matrix[3*nargs_fixed+2] = x23*x27 + 2*x31;
       derivative_matrix[3*nargs_fixed+3] = x25*x28 + 2*x34;
       derivative_matrix[3*nargs_fixed+4] = x29;
       derivative_matrix[3*nargs_fixed+5] = x38;
       derivative_matrix[3*nargs_fixed+6] = x38;
       derivative_matrix[3*nargs_fixed+7] = pow(R10,4) + pow(R11,4);
       derivative_matrix[3*nargs_fixed+8] = 0.0;
       derivative_matrix[3*nargs_fixed+9] = 0.0;
       derivative_matrix[4*nargs_fixed+0] = x48;
       derivative_matrix[4*nargs_fixed+1] = -x50;
       derivative_matrix[4*nargs_fixed+2] = -x52;
       derivative_matrix[4*nargs_fixed+3] = x54;
       derivative_matrix[4*nargs_fixed+4] = x57;
       derivative_matrix[4*nargs_fixed+5] = x59;
       derivative_matrix[4*nargs_fixed+6] = x61;
       derivative_matrix[4*nargs_fixed+7] = x64;
       derivative_matrix[4*nargs_fixed+8] = x69;
       derivative_matrix[4*nargs_fixed+9] = x71;
       derivative_matrix[5*nargs_fixed+0] = -x48;
       derivative_matrix[5*nargs_fixed+1] = x50;
       derivative_matrix[5*nargs_fixed+2] = x52;
       derivative_matrix[5*nargs_fixed+3] = -x54;
       derivative_matrix[5*nargs_fixed+4] = -x57;
       derivative_matrix[5*nargs_fixed+5] = -x59;
       derivative_matrix[5*nargs_fixed+6] = -x61;
       derivative_matrix[5*nargs_fixed+7] = -x64;
       derivative_matrix[5*nargs_fixed+8] = -x69;
       derivative_matrix[5*nargs_fixed+9] = -x71;
    }
}

result_list[0]=B00;
result_list[1]=B01;
result_list[2]=B10;
result_list[3]=B11;
result_list[4]=Omega01;
result_list[5]=Omega10;
"""

    # We expect 10 scales (4 x R, 4 x grad(u), 2 x ev) and return 6 scalars (4 x B, 2 x Omega)
    def get_num_returned_scalars(self, nargs: int) -> int:
        assert nargs==10
        return 6

    # Assemble back to a list
    def process_result_list_to_results(self, result_list: list["Expression"]) -> tuple["ExpressionOrNum", ...]:
        se= (lambda x:subexpression(x)) if self.use_subexpression else (lambda x:x)
        B=se(matrix([[result_list[0],result_list[1]],[result_list[2],result_list[3]]]))
        Omega=se(matrix([[0,result_list[4]],[result_list[5],0]]))
        return B,Omega
    



# Expects the diagonalizing tensor R, the velocity gradient grad(u) and the diagonal matrix ev
# Only works in 2d Cartesian!
# Returns B tensor and Omega tensor with case distinguishment
# if the eigenvalues are degenerate, return B=1/2*sym(grad(u)), Omega=0
# Else perform the transformation of the paper
class LogConfTensorDecompositionAxisymmetric(CustomMultiReturnExpression):
    def __init__(self,epsilon=1e-7,use_FD:bool | float=False,use_subexpression:bool=True) -> None:
        super().__init__()
        # eval() below is plain arithmetic and numpy calls, so its exact second derivatives
        # come out of running it on HyperDual numbers - no hand-written Hessian, and it
        # agrees with this class's own analytic Jacobian to machine precision.
        self.second_derivative_mode = "ad"
        self.epsilon=epsilon
        self.use_FD=use_FD
        self.FD_epsilon=1e-8
        if isinstance(self.use_FD,float):
            self.FD_epsilon=self.use_FD
        self.use_subexpression=use_subexpression
    
    # Take the args R, grad(u) and ev and assemple it to a list
    def process_args_to_scalar_list(self, *args: "ExpressionOrNum") -> list["ExpressionOrNum"]:
        R=args[0]
        gradu=args[1]
        ev=args[2]
        assert isinstance(R,Expression) and isinstance(gradu,Expression) and isinstance(ev,Expression)
        return [R[0,0],R[0,1],R[1,0],R[1,1],gradu[0,0],gradu[0,1],gradu[1,0],gradu[1,1],gradu[2,2],ev[0,0],ev[1,1]]
    
    # To the calculations in python, including the derivatives
    def eval(self, flag: int, arg_list: NPFloatArray, result_list: NPFloatArray, derivative_matrix: NPFloatArray) -> None:
        R=numpy.array([[arg_list[0],arg_list[1],0],[arg_list[2],arg_list[3],0],[0,0,1]])
        gradU=numpy.array([[arg_list[4],arg_list[5],0],[arg_list[6],arg_list[7],0],[0,0,arg_list[8]]])
        ev0=arg_list[9]
        ev1=arg_list[10]       
        divisor=ev1-ev0
        if abs(divisor)<self.epsilon:
            B=(gradU+numpy.transpose(gradU))/2
            Omega=numpy.zeros((3,3),dtype=numpy.float64)
            if flag and not self.use_FD:
                derivative_matrix.fill(0.0)
                derivative_matrix[0,4] = 1.0
                derivative_matrix[1,5] = 1.0/2.0
                derivative_matrix[1,6] = 1.0/2.0
                derivative_matrix[2,5] = 1.0/2.0
                derivative_matrix[2,6] = 1.0/2.0
                derivative_matrix[3,7] = 1.0
                derivative_matrix[4,8] = 1.0
        else:
            m=numpy.matmul(numpy.matmul(numpy.transpose(R),gradU),R)
            omega_val=(ev1*m[0,1]+ev0*m[1,0])/divisor
            B=numpy.matmul(numpy.matmul(R,numpy.array([[m[0,0],0,0],[0,m[1,1],0],[0,0,gradU[2,2]]])),numpy.transpose(R))   
            Omega=numpy.matmul(numpy.matmul(R,numpy.array([[0,omega_val,0],[-omega_val,0,0],[0,0,0]])),numpy.transpose(R))      
            if flag and not self.use_FD:
                x0 = R[1,0]**2
                x1 = gradU[1,1]*x0
                x2 = R[0,0]**2
                x3 = gradU[0,0]*x2
                x4 = R[0,0]*gradU[0,1]
                x5 = 3*R[1,0]
                x6 = R[0,0]*gradU[1,0]
                x7 = x4*x5 + x5*x6
                x8 = R[1,1]**2
                x9 = gradU[1,1]*x8
                x10 = R[0,1]**2
                x11 = gradU[0,0]*x10
                x12 = R[0,1]*gradU[0,1]
                x13 = 3*R[1,1]
                x14 = R[0,1]*gradU[1,0]
                x15 = x12*x13 + x13*x14
                x16 = R[1,0]*gradU[1,1]
                x17 = R[1,1]*gradU[1,1]
                x18 = R[0,0]**3*R[1,0] + R[0,1]**3*R[1,1]
                x19 = x0*x2 + x10*x8
                x20 = 2*R[1,0]
                x21 = x20*x4 + x20*x6
                x22 = R[1,0]*(x1 + x21 + 3*x3)
                x23 = 2*R[1,1]
                x24 = x12*x23 + x14*x23
                x25 = R[1,1]*(3*x11 + x24 + x9)
                x26 = R[0,0]*(3*x1 + x21 + x3)
                x27 = R[0,1]*(x11 + x24 + 3*x9)
                x28 = R[0,0]*R[1,0]**3 + R[0,1]*R[1,1]**3
                x29 = R[1,0]*gradU[0,1]
                x30 = R[1,0]*gradU[1,0]
                x31 = R[0,0]*gradU[0,0]
                x32 = R[1,1]*gradU[0,1]
                x33 = R[1,1]*gradU[1,0]
                x34 = R[0,1]*gradU[0,0]
                x35 = ev0 - ev1
                x36 = 1/x35
                x37 = x33 + x34
                x38 = ev0*x37 + ev1*(x32 + x34)
                x39 = R[0,0]*R[1,1]
                x40 = x12 + x17
                x41 = R[0,0]*x37 + R[1,0]*x40
                x42 = x30 + x31
                x43 = x16 + x4
                x44 = R[0,1]*x42 + R[1,1]*x43
                x45 = ev0*x41 + ev1*x44
                x46 = -R[0,1]*R[1,0]*x38 + R[1,1]*x45 + x38*x39
                x47 = ev0*(x29 + x31) + ev1*x42
                x48 = R[0,1]*R[1,0]
                x49 = R[1,0]*x45 - x39*x47 + x47*x48
                x50 = ev0*x40 + ev1*(x14 + x17)
                x51 = R[0,1]*x45 - x39*x50 + x48*x50
                x52 = ev0*(x16 + x6) + ev1*x43
                x53 = R[0,0]*x45 - R[0,1]*R[1,0]*x52 + x39*x52
                x54 = ev0 + ev1
                x55 = -R[0,1]*R[1,0] + x39
                x56 = -x55
                x57 = x36*x56
                x58 = x54*x57
                x59 = R[0,0]*R[0,1]
                x60 = ev0*x48 + ev1*x39
                x61 = ev0*x39 + ev1*x48
                x62 = R[1,0]*R[1,1]
                x63 = x35**(-2)
                x64 = x35*x41
                x65 = x63*(x35*x44 + x45)
                x66 = x36*x55
                x67 = x54*x66
                
                #Jacobian entries:
                derivative_matrix.fill(0.0)
                derivative_matrix[0,0] = R[0,0]*(2*x1 + 4*x3 + x7)
                derivative_matrix[0,1] = R[0,1]*(4*x11 + x15 + 2*x9)
                derivative_matrix[0,2] = x2*(2*x16 + x4 + x6)
                derivative_matrix[0,3] = x10*(x12 + x14 + 2*x17)
                derivative_matrix[0,4] = R[0,0]**4 + R[0,1]**4
                derivative_matrix[0,5] = x18
                derivative_matrix[0,6] = x18
                derivative_matrix[0,7] = x19
                derivative_matrix[1,0] = x22
                derivative_matrix[1,1] = x25
                derivative_matrix[1,2] = x26
                derivative_matrix[1,3] = x27
                derivative_matrix[1,4] = x18
                derivative_matrix[1,5] = x19
                derivative_matrix[1,6] = x19
                derivative_matrix[1,7] = x28
                derivative_matrix[2,0] = x22
                derivative_matrix[2,1] = x25
                derivative_matrix[2,2] = x26
                derivative_matrix[2,3] = x27
                derivative_matrix[2,4] = x18
                derivative_matrix[2,5] = x19
                derivative_matrix[2,6] = x19
                derivative_matrix[2,7] = x28
                derivative_matrix[3,0] = x0*(x29 + x30 + 2*x31)
                derivative_matrix[3,1] = x8*(x32 + x33 + 2*x34)
                derivative_matrix[3,2] = R[1,0]*(4*x1 + 2*x3 + x7)
                derivative_matrix[3,3] = R[1,1]*(2*x11 + x15 + 4*x9)
                derivative_matrix[3,4] = x19
                derivative_matrix[3,5] = x28
                derivative_matrix[3,6] = x28
                derivative_matrix[3,7] = R[1,0]**4 + R[1,1]**4
                derivative_matrix[4,8] = 1.0
                derivative_matrix[5,0] = -x36*x46
                derivative_matrix[5,1] = x36*x49
                derivative_matrix[5,2] = x36*x51
                derivative_matrix[5,3] = -x36*x53
                derivative_matrix[5,4] = x58*x59
                derivative_matrix[5,5] = x57*x60
                derivative_matrix[5,6] = x57*x61
                derivative_matrix[5,7] = x58*x62
                derivative_matrix[5,9] = x63*(x45*x55 + x56*x64)
                derivative_matrix[5,10] = x56*x65
                derivative_matrix[6,0] = x36*x46
                derivative_matrix[6,1] = -x36*x49
                derivative_matrix[6,2] = -x36*x51
                derivative_matrix[6,3] = x36*x53
                derivative_matrix[6,4] = x59*x67
                derivative_matrix[6,5] = x60*x66
                derivative_matrix[6,6] = x61*x66
                derivative_matrix[6,7] = x62*x67
                derivative_matrix[6,9] = x63*(x45*x56 + x55*x64)
                derivative_matrix[6,10] = x55*x65


        result_list[0]=B[0,0]
        result_list[1]=B[0,1]
        result_list[2]=B[1,0]
        result_list[3]=B[1,1]
        result_list[4]=B[2,2]
        result_list[5]=Omega[0,1]
        result_list[6]=Omega[1,0]

        if flag and self.use_FD:
            self.fill_python_derivatives_by_FD(arg_list,result_list,derivative_matrix,fd_epsilion=self.FD_epsilon)


    # Do the calculations in C, including the derivatives
    def generate_c_code(self) -> str:
        code= """
const double R00=arg_list[0];
const double R01=arg_list[1];
const double R10=arg_list[2];
const double R11=arg_list[3];
const double gradU00=arg_list[4];
const double gradU01=arg_list[5];
const double gradU10=arg_list[6];
const double gradU11=arg_list[7];
const double gradU22=arg_list[8];
const double ev0=arg_list[9];
const double ev1=arg_list[10];

const unsigned nargs_fixed=11;
const unsigned nret_fixed=7;

double B00,B01,B10,B11,B22,Omega01,Omega10;
B22=gradU22;

const double divisor=ev1-ev0;
if (fabs(divisor)<"""+str(self.epsilon)+""")
{
   B00=gradU00;
   B10=B01=gradU01/2.0 + gradU10/2.0;   
   B11=gradU11;
   Omega01=Omega10=0.0;
"""
        if not self.use_FD:
            code+="""   if (flag)
   {
       for (unsigned int i=0;i<nargs_fixed*nret_fixed;i++) derivative_matrix[i]=0.0;
       derivative_matrix[0*nargs_fixed+4] = derivative_matrix[3*nargs_fixed+7] = derivative_matrix[4*nargs_fixed+8] = 1.0;
       derivative_matrix[1*nargs_fixed+5] = derivative_matrix[1*nargs_fixed+6] = derivative_matrix[2*nargs_fixed+5] = derivative_matrix[2*nargs_fixed+6] =1.0/2.0;           
   }
"""
        code+="""
}
else
{
   const double _temp1=R00*gradU01 + R10*gradU11;
   const double _temp2=R01*gradU00 + R11*gradU10;
   const double _temp3=R01*gradU01 + R11*gradU11;
   const double _temp4=R00*gradU00 + R10*gradU10;
	const double m00=R00*_temp4 + R10*_temp1;
	const double m01=R01*_temp4 + R11*_temp1;
	const double m10=R00*_temp2 + R10*_temp3;
	const double m11=R01*_temp2 + R11*_temp3;
   double omega_val=(ev1*m01+ev0*m10)/divisor;
   B00=R00*R00*(R00*_temp4 + R10*_temp1) + R01*R01*(R01*_temp2 + R11*_temp3);
	B01=R00*R10*(R00*_temp4 + R10*_temp1) + R01*R11*(R01*_temp2 + R11*_temp3);
	B10=R00*R10*(R00*_temp4 + R10*_temp1) + R01*R11*(R01*_temp2 + R11*_temp3);
	B11=R10*R10*(R00*_temp4 + R10*_temp1) + R11*R11*(R01*_temp2 + R11*_temp3);

	Omega01= R00*R11*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1) - R01*R10*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1);
	Omega10= -R00*R11*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1) + R01*R10*(ev0*(R00*_temp2 + R10*_temp3) + ev1*(R01*_temp4 + R11*_temp1))/(-ev0 + ev1);
"""
        if not self.use_FD:
            code+="""   if (flag)
   {
       const double x0 = pow(R10, 2);
        const double x1 = gradU11*x0;
        const double x2 = pow(R00, 2);
        const double x3 = gradU00*x2;
        const double x4 = R00*gradU01;
        const double x5 = 3*R10;
        const double x6 = R00*gradU10;
        const double x7 = x4*x5 + x5*x6;
        const double x8 = pow(R11, 2);
        const double x9 = gradU11*x8;
        const double x10 = pow(R01, 2);
        const double x11 = gradU00*x10;
        const double x12 = R01*gradU01;
        const double x13 = 3*R11;
        const double x14 = R01*gradU10;
        const double x15 = x12*x13 + x13*x14;
        const double x16 = R10*gradU11;
        const double x17 = R11*gradU11;
        const double x18 = pow(R00, 3)*R10 + pow(R01, 3)*R11;
        const double x19 = x0*x2 + x10*x8;
        const double x20 = 2*R10;
        const double x21 = x20*x4 + x20*x6;
        const double x22 = R10*(x1 + x21 + 3*x3);
        const double x23 = 2*R11;
        const double x24 = x12*x23 + x14*x23;
        const double x25 = R11*(3*x11 + x24 + x9);
        const double x26 = R00*(3*x1 + x21 + x3);
        const double x27 = R01*(x11 + x24 + 3*x9);
        const double x28 = R00*pow(R10, 3) + R01*pow(R11, 3);
        const double x29 = R10*gradU01;
        const double x30 = R10*gradU10;
        const double x31 = R00*gradU00;
        const double x32 = R11*gradU01;
        const double x33 = R11*gradU10;
        const double x34 = R01*gradU00;
        const double x35 = ev0 - ev1;
        const double x36 = 1.0/x35;
        const double x37 = x33 + x34;
        const double x38 = ev0*x37 + ev1*(x32 + x34);
        const double x39 = R00*R11;
        const double x40 = x12 + x17;
        const double x41 = R00*x37 + R10*x40;
        const double x42 = x30 + x31;
        const double x43 = x16 + x4;
        const double x44 = R01*x42 + R11*x43;
        const double x45 = ev0*x41 + ev1*x44;
        const double x46 = -R01*R10*x38 + R11*x45 + x38*x39;
        const double x47 = ev0*(x29 + x31) + ev1*x42;
        const double x48 = R01*R10;
        const double x49 = R10*x45 - x39*x47 + x47*x48;
        const double x50 = ev0*x40 + ev1*(x14 + x17);
        const double x51 = R01*x45 - x39*x50 + x48*x50;
        const double x52 = ev0*(x16 + x6) + ev1*x43;
        const double x53 = R00*x45 - R01*R10*x52 + x39*x52;
        const double x54 = ev0 + ev1;
        const double x55 = -R01*R10 + x39;
        const double x56 = -x55;
        const double x57 = x36*x56;
        const double x58 = x54*x57;
        const double x59 = R00*R01;
        const double x60 = ev0*x48 + ev1*x39;
        const double x61 = ev0*x39 + ev1*x48;
        const double x62 = R10*R11;
        const double x63 = pow(x35, -2);
        const double x64 = x35*x41;
        const double x65 = x63*(x35*x44 + x45);
        const double x66 = x36*x55;
        const double x67 = x54*x66;
       
       //Jacobian entries:       
        derivative_matrix[0*nargs_fixed+0]=R00*(2*x1 + 4*x3 + x7);
        derivative_matrix[0*nargs_fixed+1]=R01*(4*x11 + x15 + 2*x9);
        derivative_matrix[0*nargs_fixed+2]=x2*(2*x16 + x4 + x6);
        derivative_matrix[0*nargs_fixed+3]=x10*(x12 + x14 + 2*x17);
        derivative_matrix[0*nargs_fixed+4]=pow(R00, 4) + pow(R01, 4);
        derivative_matrix[0*nargs_fixed+5]=x18;
        derivative_matrix[0*nargs_fixed+6]=x18;
        derivative_matrix[0*nargs_fixed+7]=x19;
        derivative_matrix[0*nargs_fixed+8]=0.0;
        derivative_matrix[0*nargs_fixed+9]=0.0;
        derivative_matrix[0*nargs_fixed+10]=0.0;
        derivative_matrix[1*nargs_fixed+0]=x22;
        derivative_matrix[1*nargs_fixed+1]=x25;
        derivative_matrix[1*nargs_fixed+2]=x26;
        derivative_matrix[1*nargs_fixed+3]=x27;
        derivative_matrix[1*nargs_fixed+4]=x18;
        derivative_matrix[1*nargs_fixed+5]=x19;
        derivative_matrix[1*nargs_fixed+6]=x19;
        derivative_matrix[1*nargs_fixed+7]=x28;
        derivative_matrix[1*nargs_fixed+8]=0.0;
        derivative_matrix[1*nargs_fixed+9]=0.0;
        derivative_matrix[1*nargs_fixed+10]=0.0;
        derivative_matrix[2*nargs_fixed+0]=x22;
        derivative_matrix[2*nargs_fixed+1]=x25;
        derivative_matrix[2*nargs_fixed+2]=x26;
        derivative_matrix[2*nargs_fixed+3]=x27;
        derivative_matrix[2*nargs_fixed+4]=x18;
        derivative_matrix[2*nargs_fixed+5]=x19;
        derivative_matrix[2*nargs_fixed+6]=x19;
        derivative_matrix[2*nargs_fixed+7]=x28;
        derivative_matrix[2*nargs_fixed+8]=0.0;
        derivative_matrix[2*nargs_fixed+9]=0.0;
        derivative_matrix[2*nargs_fixed+10]=0.0;
        derivative_matrix[3*nargs_fixed+0]=x0*(x29 + x30 + 2*x31);
        derivative_matrix[3*nargs_fixed+1]=x8*(x32 + x33 + 2*x34);
        derivative_matrix[3*nargs_fixed+2]=R10*(4*x1 + 2*x3 + x7);
        derivative_matrix[3*nargs_fixed+3]=R11*(2*x11 + x15 + 4*x9);
        derivative_matrix[3*nargs_fixed+4]=x19;
        derivative_matrix[3*nargs_fixed+5]=x28;
        derivative_matrix[3*nargs_fixed+6]=x28;
        derivative_matrix[3*nargs_fixed+7]=pow(R10, 4) + pow(R11, 4);
        derivative_matrix[3*nargs_fixed+8]=0.0;
        derivative_matrix[3*nargs_fixed+9]=0.0;
        derivative_matrix[3*nargs_fixed+10]=0.0;
        derivative_matrix[4*nargs_fixed+0]=0.0;
        derivative_matrix[4*nargs_fixed+1]=0.0;
        derivative_matrix[4*nargs_fixed+2]=0.0;
        derivative_matrix[4*nargs_fixed+3]=0.0;
        derivative_matrix[4*nargs_fixed+4]=0.0;
        derivative_matrix[4*nargs_fixed+5]=0.0;
        derivative_matrix[4*nargs_fixed+6]=0.0;
        derivative_matrix[4*nargs_fixed+7]=0.0;
        derivative_matrix[4*nargs_fixed+8]=1.0;
        derivative_matrix[4*nargs_fixed+9]=0.0;
        derivative_matrix[4*nargs_fixed+10]=0.0;
        derivative_matrix[5*nargs_fixed+0]=-x36*x46;
        derivative_matrix[5*nargs_fixed+1]=x36*x49;
        derivative_matrix[5*nargs_fixed+2]=x36*x51;
        derivative_matrix[5*nargs_fixed+3]=-x36*x53;
        derivative_matrix[5*nargs_fixed+4]=x58*x59;
        derivative_matrix[5*nargs_fixed+5]=x57*x60;
        derivative_matrix[5*nargs_fixed+6]=x57*x61;
        derivative_matrix[5*nargs_fixed+7]=x58*x62;
        derivative_matrix[5*nargs_fixed+8]=0.0;
        derivative_matrix[5*nargs_fixed+9]=x63*(x45*x55 + x56*x64);
        derivative_matrix[5*nargs_fixed+10]=x56*x65;
        derivative_matrix[6*nargs_fixed+0]=x36*x46;
        derivative_matrix[6*nargs_fixed+1]=-x36*x49;
        derivative_matrix[6*nargs_fixed+2]=-x36*x51;
        derivative_matrix[6*nargs_fixed+3]=x36*x53;
        derivative_matrix[6*nargs_fixed+4]=x59*x67;
        derivative_matrix[6*nargs_fixed+5]=x60*x66;
        derivative_matrix[6*nargs_fixed+6]=x61*x66;
        derivative_matrix[6*nargs_fixed+7]=x62*x67;
        derivative_matrix[6*nargs_fixed+8]=0.0;
        derivative_matrix[6*nargs_fixed+9]=x63*(x45*x56 + x55*x64);
        derivative_matrix[6*nargs_fixed+10]=x55*x65;
    }"""
        code+="""
}

result_list[0]=B00;
result_list[1]=B01;
result_list[2]=B10;
result_list[3]=B11;
result_list[4]=B22;
result_list[5]=Omega01;
result_list[6]=Omega10;
"""
        if self.use_FD:
            code+="""
FILL_MULTI_RET_JACOBIAN_BY_FD(1.0e-8)
"""
        return code

    # We expect 11 scales (4 x R, 5 x grad(u), 2 x ev) and return 7 scalars (5 x B, 2 x Omega)
    def get_num_returned_scalars(self, nargs: int) -> int:
        assert nargs==11
        return 7

    # Assemble back to a list
    def process_result_list_to_results(self, result_list: list["Expression"]) -> tuple["ExpressionOrNum", ...]:
        se= (lambda x:subexpression(x)) if self.use_subexpression else (lambda x:x)
        B=se(matrix([[result_list[0],result_list[1],0],[result_list[2],result_list[3],0],[0,0,result_list[4]]]))
        Omega=se(matrix([[0,result_list[5],0],[result_list[6],0,0],[0,0,0]]))
        return B,Omega
    



class SymmetricMatrixExponential(CustomMultiReturnExpression):    
    @_deprecated_kwargs(coordinate_system="coordsys")
    def __init__(self,coordsys:BaseCoordinateSystem,dim:int,scale:ExpressionOrNum | str=1,fill_to_max_vector_dim:bool=True,use_FD:bool | float=False,use_subexpression:bool=True) -> None:
        super().__init__()
        # eval() below is plain arithmetic and numpy calls, so its exact second derivatives
        # come out of running it on HyperDual numbers - no hand-written Hessian, and it
        # agrees with this class's own analytic Jacobian to machine precision.
        self.second_derivative_mode = "ad"
        if isinstance(coordsys,AxisymmetricCoordinateSystem):
            if isinstance(coordsys,AxisymmetryBreakingCoordinateSystem):
                raise RuntimeError("Not implemented for this coordinate system: "+str(coordsys))
            self.axisymmetric=True
        elif isinstance(coordsys,CartesianCoordinateSystem):
            self.axisymmetric=False
        else:
            raise RuntimeError("Not implemented for this coordinate system: "+str(coordsys))
    
        self.dim=dim
        if self.dim!=2:
            raise RuntimeError("Currently only implemented for 2 dimensional tensors")        
        if isinstance(scale,str):
            scale=scale_factor(scale)
        self.scale=scale
        self.fill_to_max_vector_dim=fill_to_max_vector_dim # Fill to 3x3 [Filled with 0] or keep it at dim x dim ?
        self.use_FD=use_FD
        self.FD_epsilon=1e-8
        if isinstance(self.use_FD,float):
            self.FD_epsilon=self.use_FD
        self.use_subexpression=use_subexpression

    # Input arguments, i.e. the tensor, to scalar list
    def process_args_to_scalar_list(self,*args: ExpressionOrNum)->list[ExpressionOrNum]:
        assert len(args)==1
        M=args[0]
        assert isinstance(M,Expression)
        if not self.axisymmetric:
            if self.dim==2:
                return [M[0,0]/self.scale,M[0,1]/self.scale,M[1,1]/self.scale] # Nondimensional relevant matrix entries 
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            raise RuntimeError("TODO: Axisymmetric case here")
        

    # How many scalar values will be returned. You can also check the number of scalar input values here
    def get_num_returned_scalars(self,nargs:int)->int:
        if not self.axisymmetric:
            if self.dim==2:
                if nargs!=3:
                    raise RuntimeError("Expected 3 input arguments!")
                return 3
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            raise RuntimeError("TODO: Axisymmetric case here")


    # Evaluate the function. Depending on the case, we will call a specific routine
    def eval(self,flag:int,arg_list:NPFloatArray,result_list:NPFloatArray,derivative_matrix:NPFloatArray):
        if not self.axisymmetric:
            if self.dim==2:
                self.eval_2d_cartesian(flag,arg_list,result_list,derivative_matrix) # Call the Python eval for 2d Cartesian
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            raise RuntimeError("TODO: Axisymmetric case here")
        
    # 2d Cartesian case, evaluation and Jacobian
    def eval_2d_cartesian(self,flag:int,arg_list:NPFloatArray,result_list:NPFloatArray,derivative_matrix:NPFloatArray):

        a11=arg_list[0]
        a12=arg_list[1]
        a22=arg_list[2]

        mu_eps=0
        # numpy rather than math here so that the very same code can be run on HyperDual numbers to
        # get its exact derivatives (fill_python_derivatives_by_AD): math.sqrt() would coerce them
        # to plain floats and quietly drop every derivative, while numpy dispatches to the object.
        mu = numpy.sqrt((a11-a22)**2 + 4*a12**2)/2
        eApD2 = numpy.exp((a11+a22)/2)
        AmD2 = (a11 - a22)/2.
        coshMu = numpy.cosh(mu)
        if mu<=mu_eps:
            sinchMu=1.0
        else:
            sinchMu=numpy.sinh(mu)/mu
        result_list[0] = eApD2 * (coshMu + AmD2*sinchMu)
        result_list[1] = eApD2 * a12 * sinchMu
        result_list[2] = eApD2 * (coshMu - AmD2*sinchMu)

        
        if flag:
            if self.use_FD:
                self.fill_python_derivatives_by_FD(arg_list,result_list,derivative_matrix,self.FD_epsilon)
            else:
                if mu>mu_eps:
                    x0 = a12**2
                    x1 = 4*x0
                    x2 = a11 - a22
                    x3 = x1 + x2**2
                    x4 = math.sqrt(x3)
                    x5 = x4/2
                    x6 = math.cosh(x5)
                    x7 = 0.5*a11 - 0.5*a22
                    x8 = 1/x4
                    x9 = math.sinh(x5)
                    x10 = x8*x9
                    x11 = 2*x10
                    x12 = x11*x7
                    x13 = math.exp(a11/2 + a22/2)
                    x14 = x13/2
                    x15 = x14*(x12 + x6)
                    x16 = x10/2
                    x17 = 1.0*x10
                    x18 = x2*x7
                    x19 = x6/x3
                    x20 = -x2
                    x21 = x20*x7
                    x22 = x9/x3**(3/2)
                    x23 = 2*x22
                    x24 = x17 + x18*x19 + x21*x23
                    x25 = a12*x11
                    x26 = a12*x7
                    x27 = 8*x22
                    x28 = x26*x27
                    x29 = 4*x19*x26
                    x30 = -x17 + x18*x23 + x19*x21
                    x31 = a12*x13
                    x32 = x10*x31
                    x33 = x19*x31
                    x34 = x23*x31
                    x35 = x14*(-x12 + x6)
                    #Jacobian entries:
                    derivative_matrix[0,0] = x13*(x16*x2 + x24) + x15
                    derivative_matrix[0,1] = x13*(x25 - x28 + x29)
                    derivative_matrix[0,2] = x13*(x16*x20 + x30) + x15
                    derivative_matrix[1,0] = x2*x33 + x20*x34 + x32
                    derivative_matrix[1,1] = -x0*x13*x27 + x1*x13*x19 + x11*x13
                    derivative_matrix[1,2] = x2*x34 + x20*x33 + x32
                    derivative_matrix[2,0] = x13*(x2*x8*x9/2 - x24) + x35
                    derivative_matrix[2,1] = x13*(x25 + x28 - x29)
                    derivative_matrix[2,2] = x13*(x20*x8*x9/2 - x30) + x35
                else:
                    x0 = 0.5*a11
                    x1 = 0.5*a22
                    x2 = a11 - a22
                    x3 = math.sqrt(4*a12**2 + x2**2)
                    x4 = x3/2
                    x5 = math.cosh(x4)
                    x6 = math.exp(a11/2 + a22/2)
                    x7 = x6/2
                    x8 = x7*(x0 - x1 + x5)
                    x9 = 1
                    x10 = x9/2
                    x11 = x10*x2
                    x12 = 2*a12*x6*x9
                    x13 = -x10*x2
                    x14 = a12*x7
                    x15 = x7*(-x0 + x1 + x5)
                    #Jacobian entries:
                    derivative_matrix[0,0] = x6*(x11 + 0.5) + x8
                    derivative_matrix[0,1] = x12
                    derivative_matrix[0,2] = x6*(x13 - 0.5) + x8
                    derivative_matrix[1,0] = x14
                    derivative_matrix[1,1] = x6
                    derivative_matrix[1,2] = x14
                    derivative_matrix[2,0] = x15 + x6*(x11 - 0.5)
                    derivative_matrix[2,1] = x12
                    derivative_matrix[2,2] = x15 + x6*(x13 + 0.5)

    def generate_c_code_2d_cartesian(self)->str:
        res= """
        const double a11=arg_list[0];
        const double a12=arg_list[1];
        const double a22=arg_list[2];
        const double mu = sqrt(pow(a11-a22,2) + 4*a12*a12)/2.;
        const double eApD2 = exp((a11+a22)/2.);
        const double AmD2 = (a11 - a22)/2.;
        const double coshMu = cosh(mu);
        double sinchMu;
        const double mu_eps=1e-9;
        if (mu<mu_eps)
        {
         sinchMu=1.0;
        }
        else
        {
         sinchMu=sinh(mu)/mu;
        }            
        result_list[0] = eApD2 * (coshMu + AmD2*sinchMu);
        result_list[1] = eApD2 * a12 * sinchMu;
        result_list[2] = eApD2 * (coshMu - AmD2*sinchMu);
        """
        if not self.use_FD:
            res+="""
        if (flag)
        {
            if (mu>mu_eps)
            {
                const double x0 = pow(a12,2);
                const double x1 = 4*x0;
                const double x2 = a11 - a22;
                const double x3 = x1 + pow(x2,2);
                const double x4 = sqrt(x3);
                const double x5 = x4/2.0;
                const double x6 = cosh(x5);
                const double x7 = 0.5*a11 - 0.5*a22;
                const double x8 = 1.0/x4;
                const double x9 = sinh(x5);
                const double x10 = x8*x9;
                const double x11 = 2*x10;
                const double x12 = x11*x7;
                const double x13 = exp(a11/2.0 + a22/2.0);
                const double x14 = x13/2.0;
                const double x15 = x14*(x12 + x6);
                const double x16 = x10/2.0;
                const double x17 = 1.0*x10;
                const double x18 = x2*x7;
                const double x19 = x6/x3;
                const double x20 = -x2;
                const double x21 = x20*x7;
                const double x22 = x9/pow(x3,3.0/2.0);
                const double x23 = 2*x22;
                const double x24 = x17 + x18*x19 + x21*x23;
                const double x25 = a12*x11;
                const double x26 = a12*x7;
                const double x27 = 8*x22;
                const double x28 = x26*x27;
                const double x29 = 4*x19*x26;
                const double x30 = -x17 + x18*x23 + x19*x21;
                const double x31 = a12*x13;
                const double x32 = x10*x31;
                const double x33 = x19*x31;
                const double x34 = x23*x31;
                const double x35 = x14*(-x12 + x6);
                derivative_matrix[0] = x13*(x16*x2 + x24) + x15;
                derivative_matrix[1] = x13*(x25 - x28 + x29);
                derivative_matrix[2] = x13*(x16*x20 + x30) + x15;
                derivative_matrix[3] = x2*x33 + x20*x34 + x32;
                derivative_matrix[4] = -x0*x13*x27 + x1*x13*x19 + x11*x13;
                derivative_matrix[5] = x2*x34 + x20*x33 + x32;
                derivative_matrix[6] = x13*(x2*x8*x9/2 - x24) + x35;
                derivative_matrix[7] = x13*(x25 + x28 - x29);
                derivative_matrix[8] = x13*(x20*x8*x9/2 - x30) + x35;
            }
            else
            {                
                const double x0 = 0.5*a11;
                const double x1 = 0.5*a22;
                const double x2 = a11 - a22;
                const double x3 = sqrt(4*a12*a12 + x2*x2);
                const double x4 = x3/2.0;
                const double x5 = cosh(x4);
                const double x6 = exp(a11/2.0 + a22/2.0);
                const double x7 = x6/2.0;
                const double x8 = x7*(x0 - x1 + x5);
                const double x9 = 1;
                const double x10 = x9/2.0;
                const double x11 = x10*x2;
                const double x12 = 2*a12*x6*x9;
                const double x13 = -x10*x2;
                const double x14 = a12*x7;
                const double x15 = x7*(-x0 + x1 + x5);
                derivative_matrix[0] = x6*(x11 + 0.5) + x8;
                derivative_matrix[1] = x12;
                derivative_matrix[2] = x6*(x13 - 0.5) + x8;
                derivative_matrix[3] = x14;
                derivative_matrix[4] = x6;
                derivative_matrix[5] = x14;
                derivative_matrix[6] = x15 + x6*(x11 - 0.5);
                derivative_matrix[7] = x12;
                derivative_matrix[8] = x15 + x6*(x13 + 0.5);
            }
        }
        """
        else:
            res+="""
        FILL_MULTI_RET_JACOBIAN_BY_FD("""+str(self.FD_epsilon)+""")
        """
        return res

        
    # Get the C code
    def generate_c_code(self) -> str:
        if not self.axisymmetric:
            if self.dim==2:
                return self.generate_c_code_2d_cartesian() # Generate the C code for 2d Cartesian
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            raise RuntimeError("TODO: Axisymmetric case here")

    # Assemble back to a list
    def process_result_list_to_results(self, result_list: list["Expression"]) -> tuple["ExpressionOrNum", ...]:
        se:Callable[[Expression],Expression]= (lambda x:subexpression(x)) if self.use_subexpression else (lambda x:x)
        if not self.axisymmetric:
            if self.dim==2:
                return (se(matrix([[result_list[0],result_list[1]],[result_list[1],result_list[2]]],fill_to_max_vector_dim=self.fill_to_max_vector_dim)),)
            else:
                raise RuntimeError("TODO: "+str(self.dim)+"-dimensional case here")
        else:
            raise RuntimeError("TODO: Axisymmetric case here")


class LogConfGapFunctions(CustomMultiReturnExpression):
    r"""
    The three scalar functions of the eigenvalue gap that the eigen-free log-conformation terms need.

    Called with the single argument :math:`z=\left(\frac{\psi_1-\psi_0}{2}\right)^2`, i.e. a quarter of
    the squared gap between the two in-plane eigenvalues of a symmetric 2x2 tensor
    :math:`\boldsymbol{\Psi}`, which is the polynomial :math:`z=\frac{1}{4}(\Psi_{xx}-\Psi_{yy})^2+\Psi_{xy}^2`
    of its entries. Returns, with :math:`y=\sqrt{z}`,

    * :math:`\cosh y` and :math:`\sinh(y)/y`, which give :math:`\exp(\boldsymbol{\Psi})=e^{\operatorname{tr}\boldsymbol{\Psi}/2}\left[\cosh y\,\mathbf{I}+\frac{\sinh y}{y}\boldsymbol{\Psi}'\right]` with :math:`\boldsymbol{\Psi}'` the deviatoric part,
    * :math:`f=\frac{y\coth y-1}{2y^2}`, the factor of the Fattal-Kupferman rotation term once the
      :math:`1/(\lambda_1-\lambda_0)` of the eigenframe decomposition is multiplied out.

    All three are entire functions of z, so values and derivatives of any order are smooth at the
    degenerate point z=0 (isotropic conformation). That is the point of passing z rather than
    :math:`\sqrt{z}`: the derivative of the square root would be singular there.

    Internally everything is expressed through :math:`\varphi_n(z)=\sum_k (z/2)^k/(k!\,(2n+2k+1)!!)`
    (modified spherical Bessel functions, :math:`\varphi_n=i_n(y)/y^n`), with
    :math:`\varphi_n'=\varphi_{n+1}/2`: :math:`\sinh(y)/y=\varphi_0`, :math:`\cosh y=\varphi_0+z\varphi_1`,
    :math:`f=\varphi_1/(2\varphi_0)`. The series is used below z=4, the closed forms with the upward
    recurrence :math:`\varphi_{n+1}=(\varphi_{n-1}-(2n+1)\varphi_n)/z` above, where it loses at most
    about one digit.
    """

    series_limit = 4.0

    def __init__(self) -> None:
        super().__init__()

    def get_num_returned_scalars(self, nargs: int) -> int:
        if nargs != 1:
            raise RuntimeError("LogConfGapFunctions takes a single argument")
        return 3

    @classmethod
    def phi(cls, z: float) -> list[float]:
        """phi_0 .. phi_3 at z"""
        if z < cls.series_limit:
            res = []
            for n in range(4):
                t = 1.0
                for j in range(1, 2 * n + 2, 2):
                    t /= j
                s = t
                for k in range(60):
                    t *= 0.5 * z / ((k + 1) * (2 * n + 2 * k + 3))
                    s += t
                    if abs(t) <= 1e-17 * abs(s):
                        break
                res.append(s)
            return res
        y = numpy.sqrt(z)
        p0 = numpy.sinh(y) / y
        p1 = (numpy.cosh(y) - p0) / z
        p2 = (p0 - 3 * p1) / z
        p3 = (p1 - 5 * p2) / z
        return [p0, p1, p2, p3]

    def _all(self, z: float):
        p0, p1, p2, p3 = self.phi(z)
        values = [p0 + z * p1, p0, p1 / (2 * p0)]
        first = [p0 / 2, p1 / 2, (p2 * p0 - p1 * p1) / (4 * p0 * p0)]
        second = [p1 / 4, p2 / 4, ((p3 * p0 - p1 * p2) * p0 / 2 - (p2 * p0 - p1 * p1) * p1) / (4 * p0 ** 3)]
        return values, first, second

    def eval(self, flag: int, arg_list: NPFloatArray, result_list: NPFloatArray, derivative_matrix: NPFloatArray) -> None:
        values, first, _ = self._all(arg_list[0])
        result_list[:] = values
        if flag:
            derivative_matrix[:, 0] = first

    def eval_second_derivatives(self, arg_list: NPFloatArray, result_list: NPFloatArray, derivative_matrix: NPFloatArray, second_derivative_tensor: NPFloatArray) -> None:
        values, first, second = self._all(arg_list[0])
        result_list[:] = values
        derivative_matrix[:, 0] = first
        second_derivative_tensor[:, 0, 0] = second

    _C_PHI = """
        const double z=arg_list[0];
        double phi[4];
        if (z<%s)
        {
          int n,k,j;
          for (n=0;n<4;n++)
          {
            double t=1.0, s;
            for (j=1;j<=2*n+1;j+=2) t/=j;
            s=t;
            for (k=0;k<60;k++)
            {
              t*=0.5*z/((k+1)*(2*n+2*k+3));
              s+=t;
              if (fabs(t)<=1e-17*fabs(s)) break;
            }
            phi[n]=s;
          }
        }
        else
        {
          const double y=sqrt(z);
          phi[0]=sinh(y)/y;
          phi[1]=(cosh(y)-phi[0])/z;
          phi[2]=(phi[0]-3*phi[1])/z;
          phi[3]=(phi[1]-5*phi[2])/z;
        }
        result_list[0]=phi[0]+z*phi[1];
        result_list[1]=phi[0];
        result_list[2]=phi[1]/(2*phi[0]);
        """

    def generate_c_code(self) -> str:
        return "// LogConfGapFunctions\n        {" + (self._C_PHI % repr(self.series_limit)) + """
        if (flag)
        {
          derivative_matrix[0]=phi[0]/2;
          derivative_matrix[1]=phi[1]/2;
          derivative_matrix[2]=(phi[2]*phi[0]-phi[1]*phi[1])/(4*phi[0]*phi[0]);
        }
        }
        """

    def generate_c_code_second_derivatives(self) -> str:
        # Not via CURRENT_MULTIRET_FUNCTION: all three orders come out of the same four phi's.
        return "// LogConfGapFunctions, second derivatives\n        {" + (self._C_PHI % repr(self.series_limit)) + """
        derivative_matrix[0]=phi[0]/2;
        derivative_matrix[1]=phi[1]/2;
        derivative_matrix[2]=(phi[2]*phi[0]-phi[1]*phi[1])/(4*phi[0]*phi[0]);
        second_derivative_tensor[0]=phi[1]/4;
        second_derivative_tensor[1]=phi[2]/4;
        second_derivative_tensor[2]=((phi[3]*phi[0]-phi[1]*phi[2])*phi[0]/2-(phi[2]*phi[0]-phi[1]*phi[1])*phi[1])/(4*phi[0]*phi[0]*phi[0]);
        }
        """


class InvertMatrix(CustomMultiReturnExpression):
    """
    Inverts a 2x2 or 3x3 matrix, exploiting symmetric/antisymmetric structure
    if present, and returns the derivatives of the inverse entries w.r.t.
    the independent matrix entries.

    matrix_type: "general", "symmetric", or "antisymmetric"
    """
    def __init__(self, n, matrix_type="general"):
        if n != 2 and n != 3:
            raise ValueError("InvertMatrix only supports n=2 or n=3")
        if matrix_type not in ("general", "symmetric", "antisymmetric"):
            raise ValueError('matrix_type must be "general", "symmetric" or "antisymmetric"')
        if matrix_type == "antisymmetric" and n == 3:
            # Any odd-dimensional skew-symmetric matrix has det=0 (det(M)=det(M^T)=det(-M)=(-1)^n det(M)).
            # So a 3x3 antisymmetric matrix is never invertible.
            raise ValueError("A 3x3 antisymmetric matrix is always singular and cannot be inverted")
        self.n = n
        self.matrix_type = matrix_type
        super().__init__()
        # eval() below is plain arithmetic and numpy calls, so its exact second derivatives
        # come out of running it on HyperDual numbers - no hand-written Hessian, and it
        # agrees with this class's own analytic Jacobian to machine precision.
        self.second_derivative_mode = "ad"

    # ---------- argument / result (de)packing ----------

    def process_args_to_scalar_list(self, *args: ExpressionOrNum) -> list[ExpressionOrNum]:
        if len(args) != 1:
            raise ValueError("InvertMatrix only supports one argument")
        M = args[0]
        assert isinstance(M,Expression)
        n = self.n
        if self.matrix_type == "general":
            return [M[r, c] for r in range(n) for c in range(n)]
        elif self.matrix_type == "symmetric":
            if n == 2:
                return [M[0, 0], M[0, 1], M[1, 1]]
            else:
                return [M[0, 0], M[0, 1], M[0, 2], M[1, 1], M[1, 2], M[2, 2]]
        elif self.matrix_type == "antisymmetric":
            # n==2 guaranteed here (n==3 rejected in __init__)
            return [M[0, 1]]
        else:
            raise ValueError("Unknown matrix_type: "+str(self.matrix_type))

    def get_num_returned_scalars(self, nargs: int) -> int:
        n = self.n
        if self.matrix_type == "general":
            return n * n
        elif self.matrix_type == "symmetric":
            return n * (n + 1) // 2
        elif self.matrix_type == "antisymmetric":
            return n * (n - 1) // 2
        else:
            raise ValueError("Unknown matrix_type: "+str(self.matrix_type))

    def process_result_list_to_results(self, result_list: list["Expression"]) -> tuple["ExpressionOrNum", ...]:
        n = self.n
        if self.matrix_type == "general":
            if n == 2:
                return (matrix([[result_list[0], result_list[1]],
                                [result_list[2], result_list[3]]]),)
            else:
                return (matrix([[result_list[0], result_list[1], result_list[2]],
                                [result_list[3], result_list[4], result_list[5]],
                                [result_list[6], result_list[7], result_list[8]]]),)
        elif self.matrix_type == "symmetric":
            if n == 2:
                return (matrix([[result_list[0], result_list[1]],
                                [result_list[1], result_list[2]]]),)
            else:
                return (matrix([[result_list[0], result_list[1], result_list[2]],
                                [result_list[1], result_list[3], result_list[4]],
                                [result_list[2], result_list[4], result_list[5]]]),)
        elif self.matrix_type == "antisymmetric":
            b_inv = result_list[0]
            return (matrix([[0, -b_inv], [b_inv, 0]]),)
        else:
            raise ValueError("Unknown matrix_type: "+str(self.matrix_type))

    # ---------- shared derivative loop ----------

    @staticmethod
    def _fill_derivatives(nres, nparam, Cs, dC, ddet, det, derivative_matrix):
        # inv_i = Cs[i]/det  =>  d(inv_i)/dparam_j = dC[i][j]/det - Cs[i]*ddet[j]/det^2
        for i in range(nres):
            for j in range(nparam):
                derivative_matrix[i, j] = dC[i][j] / det - Cs[i] * ddet[j] / (det * det)

    @staticmethod
    def _sparse_row(sparse, nparam):
        row = [0] * nparam
        for j, val in sparse.items():
            row[j] = val
        return row

    # ---------- eval ----------

    def eval(self, flag, arg_list, result_list, derivative_matrix):
        n = self.n
        mt = self.matrix_type

        if mt == "general" and n == 2:
            a, b, c, d = arg_list
            det = a * d - b * c
            Cs = [d, -b, -c, a]
            for i in range(4):
                result_list[i] = Cs[i] / det
            if flag:
                ddet = [d, -c, -b, a]  # d(det)/d(a,b,c,d)
                dC = [
                    self._sparse_row({3: 1}, 4),   # dC0/d(a,b,c,d), C0=d
                    self._sparse_row({1: -1}, 4),  # C1=-b
                    self._sparse_row({2: -1}, 4),  # C2=-c
                    self._sparse_row({0: 1}, 4),   # C3=a
                ]
                self._fill_derivatives(4, 4, Cs, dC, ddet, det, derivative_matrix)

        elif mt == "symmetric" and n == 2:
            a, b, c = arg_list
            det = a * c - b * b
            Cs = [c, -b, a]
            for i in range(3):
                result_list[i] = Cs[i] / det
            if flag:
                ddet = [c, -2 * b, a]
                dC = [
                    self._sparse_row({2: 1}, 3),
                    self._sparse_row({1: -1}, 3),
                    self._sparse_row({0: 1}, 3),
                ]
                self._fill_derivatives(3, 3, Cs, dC, ddet, det, derivative_matrix)

        elif mt == "antisymmetric" and n == 2:
            b = arg_list[0]
            det = b * b
            Cs = [b]
            result_list[0] = Cs[0] / det
            if flag:
                ddet = [2 * b]
                dC = [self._sparse_row({0: 1}, 1)]
                self._fill_derivatives(1, 1, Cs, dC, ddet, det, derivative_matrix)

        elif mt == "general" and n == 3:
            a, b, c, d, e, f, g, h, k = arg_list
            N0 = e * k - f * h
            N1 = c * h - b * k
            N2 = b * f - c * e
            N3 = f * g - d * k
            N4 = a * k - c * g
            N5 = c * d - a * f
            N6 = d * h - e * g
            N7 = b * g - a * h
            N8 = a * e - b * d
            det = a * e * k - a * f * h - b * d * k + b * f * g + c * d * h - c * e * g
            Cs = [N0, N1, N2, N3, N4, N5, N6, N7, N8]
            for i in range(9):
                result_list[i] = Cs[i] / det
            if flag:
                # Jacobi's formula: d(det)/dM_rc = adj(M)_cr = N at the transposed slot.
                # params are indexed a,b,c,d,e,f,g,h,k == M00,M01,M02,M10,M11,M12,M20,M21,M22
                ddet = [N0, N3, N6, N1, N4, N7, N2, N5, N8]
                dC = [
                    self._sparse_row({4: k, 5: -h, 7: -f, 8: e}, 9),   # N0 = e*k - f*h
                    self._sparse_row({1: -k, 2: h, 7: c, 8: -b}, 9),   # N1 = c*h - b*k
                    self._sparse_row({1: f, 2: -e, 4: -c, 5: b}, 9),  # N2 = b*f - c*e
                    self._sparse_row({3: -k, 5: g, 6: f, 8: -d}, 9),  # N3 = f*g - d*k
                    self._sparse_row({0: k, 2: -g, 6: -c, 8: a}, 9),  # N4 = a*k - c*g
                    self._sparse_row({0: -f, 2: d, 3: c, 5: -a}, 9),  # N5 = c*d - a*f
                    self._sparse_row({3: h, 4: -g, 6: -e, 7: d}, 9),  # N6 = d*h - e*g
                    self._sparse_row({0: -h, 1: g, 6: b, 7: -a}, 9),  # N7 = b*g - a*h
                    self._sparse_row({0: e, 1: -d, 3: -b, 4: a}, 9),  # N8 = a*e - b*d
                ]
                self._fill_derivatives(9, 9, Cs, dC, ddet, det, derivative_matrix)

        elif mt == "symmetric" and n == 3:
            a, b, c, d, e, g = arg_list  # a,b,c,d,e,g = M00,M01,M02,M11,M12,M22
            C00 = d * g - e * e
            C01 = c * e - b * g
            C02 = b * e - c * d
            C11 = a * g - c * c
            C12 = b * c - a * e
            C22 = a * d - b * b
            det = a * C00 + b * C01 + c * C02
            Cs = [C00, C01, C02, C11, C12, C22]
            for i in range(6):
                result_list[i] = Cs[i] / det
            if flag:
                ddet = [C00, 2 * C01, 2 * C02, C11, 2 * C12, C22]
                dC = [
                    self._sparse_row({3: g, 4: -2 * e, 5: d}, 6),   # C00
                    # C01 = c*e - b*g, so the nonzero slots are b, c, e and g. The 'c' one
                    # belongs to e (index 4), not to d (index 3): d does not appear in C01
                    # at all. Wrong index -> wrong Jacobian for a symmetric 3x3 inverse.
                    self._sparse_row({1: -g, 2: e, 4: c, 5: -b}, 6),  # C01
                    self._sparse_row({1: e, 2: -d, 3: -c, 4: b}, 6),  # C02
                    self._sparse_row({0: g, 2: -2 * c, 5: a}, 6),   # C11
                    self._sparse_row({0: -e, 1: c, 2: b, 4: -a}, 6),  # C12
                    self._sparse_row({0: d, 1: -2 * b, 3: a}, 6),   # C22
                ]
                self._fill_derivatives(6, 6, Cs, dC, ddet, det, derivative_matrix)
        else:
            raise NotImplementedError(f"InvertMatrix: n={n}, matrix_type={mt} not implemented")

    # ---------- C code generation ----------

    def generate_c_code(self) -> str:
        n = self.n
        mt = self.matrix_type
        lines = []

        def emit_loop(nres, nparam, Cs_name, dC_rows, ddet_vals):
            lines.append(f"double ddet[{nparam}]={{{','.join(str(v) for v in ddet_vals)}}};")
            lines.append(f"double dC[{nres}][{nparam}]={{")
            for row in dC_rows:
                lines.append("  {" + ",".join(str(v) for v in row) + "},")
            lines.append("};")
            lines.append(f"int nargs={nparam};")
            lines.append(f"for (int i=0;i<{nres};i++) {{")
            lines.append(f"  for (int j=0;j<{nparam};j++) {{")
            lines.append(f"    derivative_matrix[i*nargs+j]={Cs_name}[i]/det - {Cs_name}[i]*ddet[j]/(det*det);")
            lines.append("  }")
            lines.append("}")

        # NOTE: the derivative_matrix formula above intentionally reuses Cs_name for
        # both the numerator-derivative-array (dC) and the prefactor (Cs); dC and Cs
        # are DIFFERENT arrays. Fixed properly below per-branch (kept explicit, not
        # via this shared helper, to avoid the name collision this sketch shows).

        if mt == "general" and n == 2:
            lines += [
                "double a=arg_list[0];", "double b=arg_list[1];",
                "double c=arg_list[2];", "double d=arg_list[3];",
                "double det=a*d-b*c;",
                "double Cs[4]={d,-b,-c,a};",
                "result_list[0]=Cs[0]/det;", "result_list[1]=Cs[1]/det;",
                "result_list[2]=Cs[2]/det;", "result_list[3]=Cs[3]/det;",
                "if (flag) {",
                "  double ddet[4]={d,-c,-b,a};",
                "  double dC[4][4]={{0,0,0,1},{0,-1,0,0},{0,0,-1,0},{1,0,0,0}};",
                "  int nargs=4;",
                "  for (int i=0;i<4;i++) { for (int j=0;j<4;j++) {",
                "    derivative_matrix[i*nargs+j]=dC[i][j]/det - Cs[i]*ddet[j]/(det*det);",
                "  } }",
                "}",
            ]

        elif mt == "symmetric" and n == 2:
            lines += [
                "double a=arg_list[0];", "double b=arg_list[1];", "double c=arg_list[2];",
                "double det=a*c-b*b;",
                "double Cs[3]={c,-b,a};",
                "result_list[0]=Cs[0]/det;", "result_list[1]=Cs[1]/det;", "result_list[2]=Cs[2]/det;",
                "if (flag) {",
                "  double ddet[3]={c,-2*b,a};",
                "  double dC[3][3]={{0,0,1},{0,-1,0},{1,0,0}};",
                "  int nargs=3;",
                "  for (int i=0;i<3;i++) { for (int j=0;j<3;j++) {",
                "    derivative_matrix[i*nargs+j]=dC[i][j]/det - Cs[i]*ddet[j]/(det*det);",
                "  } }",
                "}",
            ]

        elif mt == "antisymmetric" and n == 2:
            lines += [
                "double b=arg_list[0];",
                "double det=b*b;",
                "double Cs[1]={b};",
                "result_list[0]=Cs[0]/det;",
                "if (flag) {",
                "  double ddet[1]={2*b};",
                "  double dC[1][1]={{1}};",
                "  int nargs=1;",
                "  for (int i=0;i<1;i++) { for (int j=0;j<1;j++) {",
                "    derivative_matrix[i*nargs+j]=dC[i][j]/det - Cs[i]*ddet[j]/(det*det);",
                "  } }",
                "}",
            ]

        elif mt == "general" and n == 3:
            lines += [
                "double a=arg_list[0];", "double b=arg_list[1];", "double c=arg_list[2];",
                "double d=arg_list[3];", "double e=arg_list[4];", "double f=arg_list[5];",
                "double g=arg_list[6];", "double h=arg_list[7];", "double k=arg_list[8];",
                "double N0=e*k-f*h;", "double N1=c*h-b*k;", "double N2=b*f-c*e;",
                "double N3=f*g-d*k;", "double N4=a*k-c*g;", "double N5=c*d-a*f;",
                "double N6=d*h-e*g;", "double N7=b*g-a*h;", "double N8=a*e-b*d;",
                "double det=a*e*k-a*f*h-b*d*k+b*f*g+c*d*h-c*e*g;",
                "double Cs[9]={N0,N1,N2,N3,N4,N5,N6,N7,N8};",
                "for (int i=0;i<9;i++) result_list[i]=Cs[i]/det;",
                "if (flag) {",
                "  double ddet[9]={N0,N3,N6,N1,N4,N7,N2,N5,N8};",
                "  double dC[9][9];",
                "  for (int i=0;i<9;i++) for (int j=0;j<9;j++) dC[i][j]=0;",
                "  dC[0][4]=k;  dC[0][5]=-h; dC[0][7]=-f; dC[0][8]=e;",
                "  dC[1][1]=-k; dC[1][2]=h;  dC[1][7]=c;  dC[1][8]=-b;",
                "  dC[2][1]=f;  dC[2][2]=-e; dC[2][4]=-c; dC[2][5]=b;",
                "  dC[3][3]=-k; dC[3][5]=g;  dC[3][6]=f;  dC[3][8]=-d;",
                "  dC[4][0]=k;  dC[4][2]=-g; dC[4][6]=-c; dC[4][8]=a;",
                "  dC[5][0]=-f; dC[5][2]=d;  dC[5][3]=c;  dC[5][5]=-a;",
                "  dC[6][3]=h;  dC[6][4]=-g; dC[6][6]=-e; dC[6][7]=d;",
                "  dC[7][0]=-h; dC[7][1]=g;  dC[7][6]=b;  dC[7][7]=-a;",
                "  dC[8][0]=e;  dC[8][1]=-d; dC[8][3]=-b; dC[8][4]=a;",
                "  int nargs=9;",
                "  for (int i=0;i<9;i++) { for (int j=0;j<9;j++) {",
                "    derivative_matrix[i*nargs+j]=dC[i][j]/det - Cs[i]*ddet[j]/(det*det);",
                "  } }",
                "}",
            ]

        elif mt == "symmetric" and n == 3:
            lines += [
                "double a=arg_list[0];", "double b=arg_list[1];", "double c=arg_list[2];",
                "double d=arg_list[3];", "double e=arg_list[4];", "double g=arg_list[5];",
                "double C00=d*g-e*e;", "double C01=c*e-b*g;", "double C02=b*e-c*d;",
                "double C11=a*g-c*c;", "double C12=b*c-a*e;", "double C22=a*d-b*b;",
                "double det=a*C00+b*C01+c*C02;",
                "double Cs[6]={C00,C01,C02,C11,C12,C22};",
                "for (int i=0;i<6;i++) result_list[i]=Cs[i]/det;",
                "if (flag) {",
                "  double ddet[6]={C00,2*C01,2*C02,C11,2*C12,C22};",
                "  double dC[6][6];",
                "  for (int i=0;i<6;i++) for (int j=0;j<6;j++) dC[i][j]=0;",
                "  dC[0][3]=g;    dC[0][4]=-2*e; dC[0][5]=d;",
                # C01=c*e-b*g, so the c belongs to e (index 4), not to d: d does not occur in C01.
                "  dC[1][1]=-g;   dC[1][2]=e;    dC[1][4]=c;   dC[1][5]=-b;",
                "  dC[2][1]=e;    dC[2][2]=-d;   dC[2][3]=-c;  dC[2][4]=b;",
                "  dC[3][0]=g;    dC[3][2]=-2*c; dC[3][5]=a;",
                "  dC[4][0]=-e;   dC[4][1]=c;    dC[4][2]=b;   dC[4][4]=-a;",
                "  dC[5][0]=d;    dC[5][1]=-2*b; dC[5][3]=a;",
                "  int nargs=6;",
                "  for (int i=0;i<6;i++) { for (int j=0;j<6;j++) {",
                "    derivative_matrix[i*nargs+j]=dC[i][j]/det - Cs[i]*ddet[j]/(det*det);",
                "  } }",
                "}",
            ]
        else:
            raise NotImplementedError(f"InvertMatrix.generate_c_code: n={n}, matrix_type={mt} not implemented")

        return "\n".join(lines)


from ..typings import _set_public_api
_set_public_api(globals())  # keep the typing helpers (Callable, List, ...) out of "from ... import *"
