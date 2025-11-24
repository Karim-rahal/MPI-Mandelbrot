#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c){
    double z_real=0;
    double z_imag=0;
    double z_real2,z_imag2,lengthsq;
    int iter=0;

    do{
        z_real2=z_real*z_real;
        z_imag2=z_imag*z_imag;

        z_imag=2*z_real*z_imag+c.imag;
        z_real=z_real2-z_imag2+c.real;
        lengthsq=z_real2+z_imag2;
        iter++;
    } while((iter<MAX_ITER)&&(lengthsq<4.0));

    return iter;
}

void save_pgm(const char *filename,int image[HEIGHT][WIDTH]) {
    FILE *pgmimg=fopen(filename,"wb");
    if(!pgmimg) {
        perror("fopen");
        return;
    }

    fprintf(pgmimg,"P2\n");
    fprintf(pgmimg,"%d %d\n",WIDTH,HEIGHT);
    fprintf(pgmimg,"255\n");

    for(int i=0;i<HEIGHT;i++) {
        for(int j=0;j<WIDTH;j++) {
            fprintf(pgmimg,"%d ",image[i][j]);
        }
        fprintf(pgmimg,"\n");
    }

    fclose(pgmimg);
}

int main(int argc,char *argv[]) {
    int rank,size;

    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

   
    int rows_per_proc=HEIGHT/size;
    int remainder=HEIGHT%size;

    int my_num_rows;
    int my_start_row;

    if(rank<remainder) {
        my_num_rows=rows_per_proc+1;
        my_start_row=rank*my_num_rows;
    } else {
        my_num_rows=rows_per_proc;
        my_start_row=rank*rows_per_proc+remainder;
    }

    int *local_data=(int *)malloc(my_num_rows*WIDTH*sizeof(int));
    if(!local_data) {
        fprintf(stderr,"Rank %d: malloc failed\n",rank);
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    struct complex c;

    double t_start = MPI_Wtime();


    for(int i=0;i<my_num_rows;i++) {
        int row=my_start_row+i;
        for (int j=0; j<WIDTH;j++) {
            c.real=(j-WIDTH/2.0)*4.0/WIDTH;
            c.imag=(row-HEIGHT/2.0)*4.0/HEIGHT;
            local_data[i*WIDTH+j]=cal_pixel(c);
        }
    }

    double t_end=MPI_Wtime();
    double local_time=t_end-t_start;
    double max_time;

    MPI_Reduce(&local_time,&max_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    int image[HEIGHT][WIDTH];

    if(rank==0){
        
        for(int i=0;i<my_num_rows;i++) {
            int row=my_start_row+i;
            for (int j=0;j<WIDTH;j++) {
                image[row][j]=local_data[i*WIDTH+j];
            }
        }

        
        for(int p=1;p<size;p++) {
            int p_rows_per_proc=rows_per_proc;
            int p_remainder=remainder;
            int p_num_rows,p_start_row;

            if(p<p_remainder) {
                p_num_rows=p_rows_per_proc+1;
                p_start_row=p*p_num_rows;
            } else {
                p_num_rows=p_rows_per_proc;
                p_start_row=p*p_rows_per_proc+p_remainder;
            }

            int *recv_buf=(int *)malloc(p_num_rows*WIDTH*sizeof(int));
            MPI_Recv(recv_buf,p_num_rows*WIDTH,MPI_INT,p,0,
                     MPI_COMM_WORLD,MPI_STATUS_IGNORE);

            
            for(int i=0;i<p_num_rows;i++) {
                int row=p_start_row+i;
                for (int j=0;j<WIDTH;j++) {
                    image[row][j]=recv_buf[i*WIDTH+j];
                }
            }

            free(recv_buf);
        }

        save_pgm("mandelbrot_static.pgm",image);
        printf("[Static] Max computation time across %d processes: %f s\n",
               size, max_time);
    } else {
        
        MPI_Send(local_data,my_num_rows*WIDTH,MPI_INT,0,0,MPI_COMM_WORLD);
    }

    free(local_data);
    MPI_Finalize();
    return 0;
}
