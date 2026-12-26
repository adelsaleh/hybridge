// ITER first wall and divertor, poloidal cross-section: x = R, y = Z in metres.
//
// Sources
// [1] M. Scotto d'Abusco, I. Kudashev, G. Giorgiani, A. Glasser-Medvedeva, F. Schwander, E. Serre,
//     J. Bucalossi, H. Bufferand, G. Ciraolo, P. Tamain, "First integrated core-edge fluid simulation
//     of ITER's Limiter-Divertor transition with SolEdge-HDG", Nuclear Materials and Energy 41 (2024)
//     101750, doi:10.1016/j.nme.2024.101750. Figs. 1 and 2a are the model for the shape, for the
//     vertical step between outer wall and outer baffle, and for the names of the components. No
//     coordinate was read off a figure.
// [2] ITER Organization, first wall and divertor contour ITER_D_2N9J75 v1.7 at 103 C, as stored in the
//     IMAS wall description sample/ITER_wall_ods.json (written 2023-12-26) of FUSE.jl,
//     https://github.com/ProjectTorreyPines/FUSE.jl (Apache-2.0). All coordinates come from its 56
//     points, given to 0.1 mm.
//
// Derived from the points of [2]
// - Inner baffle, dome and outer baffle are circles fitted to 10, 9 and 10 points, which lie within
//   0.4 mm of them. Both baffles are tangent to their target.
// - Where [2] passes behind the tiles, neighbouring components are extended until they meet: the inner
//   wall by 4 cm down to the inner baffle, and each target and its reflector plate to a common corner.
// - The dome is attached to the reflector plates across the two pumping slots, as in [2]. In [1] it is
//   an island above the pump; this file needs one closed loop without holes. ITER_divertor.geo has the
//   dome as a separate body and the pumped region.

SetFactory("OpenCASCADE");
lc = 0.07;  // mesh size for direct use in Gmsh; gmsh_geo_mesh sets its own

// ---- Outer reflector plate and outer vertical target
R_ot = 5.5642;                                      // the outer target is vertical
Point(1) = {5.2723, -4.2608, 0, lc};                // plate, end at the outer pumping slot
Point(2) = {R_ot,   -4.5526, 0, lc};                // corner between plate and target

// ---- Outer baffle: circle tangent to the outer target
r_ob = 0.6480;  R_ob = R_ot + r_ob;  Z_ob = -3.8747;
R_18 = 6.2661;                                      // lower end of the outer wall
Point(101) = {R_ob, Z_ob, 0, lc};                   // centre
Point(3) = {R_ot, Z_ob, 0, lc};                     // tangent point
Point(4) = {R_18, Z_ob + Sqrt(r_ob^2 - (R_18 - R_ob)^2), 0, lc};  // below the end of the wall

// ---- Outer wall: flat panels, blanket rows 18 to 11
Point(5)  = {R_18,   -3.0434, 0, lc};
Point(6)  = {7.2824, -2.2544, 0, lc};
Point(7)  = {7.9002, -1.3372, 0, lc};
Point(8)  = {8.3057, -0.4200, 0, lc};
Point(9)  = {8.3938,  0.6354, 0, lc};
Point(10) = {8.2697,  1.6847, 0, lc};
Point(11) = {7.9062,  2.4647, 0, lc};
Point(12) = {7.4015,  3.1796, 0, lc};
Point(13) = {6.5524,  3.9256, 0, lc};

// ---- Top wall: flat panels, blanket rows 10 to 7
Point(14) = {5.7534,  4.5344, 0, lc};
Point(15) = {4.9354,  4.7196, 0, lc};
Point(16) = {4.3246,  4.3371, 0, lc};
Point(17) = {4.1253,  3.5852, 0, lc};

// ---- Inner wall: flat panels, blanket row 6, then rows 5 to 1 in one vertical line
R_iw = 4.1053;
Point(18) = {R_iw,    2.5719, 0, lc};

// ---- Inner baffle, and inner vertical target tangent to it
r_ib = 0.5158;  R_ib = 4.0108;  Z_ib = -3.0514;
a_it = 64.0*Pi/180;                                 // inclination of the inner target
l_it = 0.6725;                                      // its length
Point(102) = {R_ib, Z_ib, 0, lc};                   // centre
Point(19) = {R_iw, Z_ib + Sqrt(r_ib^2 - (R_iw - R_ib)^2), 0, lc};
R_it = R_ib + r_ib*Sin(a_it);  Z_it = Z_ib - r_ib*Cos(a_it);
Point(20) = {R_it, Z_it, 0, lc};                    // tangent point
Point(21) = {R_it - l_it*Cos(a_it), Z_it - l_it*Sin(a_it), 0, lc};  // corner between target and plate

// ---- Inner reflector plate
Point(22) = {4.4915, -3.9065, 0, lc};               // end at the inner pumping slot

// ---- Dome: circle between the two pumping slots
r_d = 0.4657;  R_d = 4.8272;  Z_d = -4.1719;
a_in = 113.0*Pi/180;  a_out = 24.0*Pi/180;          // angles of its inner and outer end
Point(103) = {R_d, Z_d, 0, lc};                     // centre
Point(23) = {R_d + r_d*Cos(a_in),  Z_d + r_d*Sin(a_in),  0, lc};
Point(24) = {R_d + r_d*Cos(a_out), Z_d + r_d*Sin(a_out), 0, lc};

// ---- Curves, counterclockwise
Line(1) = {1, 2};                                   // outer reflector plate
Line(2) = {2, 3};                                   // outer target
Circle(3) = {3, 101, 4};                            // outer baffle
Line(4) = {4, 5};                                   // gap between divertor and outer wall
Line(5) = {5, 6};                                   // outer wall, lines 5 to 12
Line(6) = {6, 7};
Line(7) = {7, 8};
Line(8) = {8, 9};
Line(9) = {9, 10};
Line(10) = {10, 11};
Line(11) = {11, 12};
Line(12) = {12, 13};
Line(13) = {13, 14};                                // top wall, lines 13 to 16; gas puff on line 13 in [1]
Line(14) = {14, 15};
Line(15) = {15, 16};
Line(16) = {16, 17};
Line(17) = {17, 18};                                // inner wall, lines 17 and 18
Line(18) = {18, 19};
Circle(19) = {19, 102, 20};                         // inner baffle
Line(20) = {20, 21};                                // inner target
Line(21) = {21, 22};                                // inner reflector plate
Line(22) = {22, 23};                                // inner pumping slot
Circle(23) = {23, 103, 24};                         // dome
Line(24) = {24, 1};                                 // outer pumping slot

Delete { Point{101, 102, 103}; }                    // centres would become nodes outside the mesh

Curve Loop(1) = {1:24};
Plane Surface(1) = {1};
// One group for the whole wall: with a second group per component, .msh files of format 2.2 would
// hold every wall edge twice.
Physical Curve("wall", 1) = {1:24};
Physical Surface("interior", 2) = {1};
Mesh.SaveAll = 0;
Mesh.MshFileVersion = 2.2;
