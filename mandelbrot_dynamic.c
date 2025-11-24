#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255

#define TAG_TASK   1
#define TAG_RESULT 2

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c) {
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
    if(!pgmimg){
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

    if(size<2){
        if(rank==0){
            fprintf(stderr,"Dynamic version requires at least 2 processes.\n");
        }
        MPI_Finalize();
        return 0;
    }

    if(rank==0) {
        
        int image[HEIGHT][WIDTH];
        int next_row=0;
        int rows_done=0;

        double t_start=MPI_Wtime();

        
        for(int p=1;p<size;p++) {
            if (next_row<HEIGHT) {
                MPI_Send(&next_row,1,MPI_INT,p,TAG_TASK,MPI_COMM_WORLD);
                next_row++;
            } else {
                int stop=-1;
                MPI_Send(&stop,1,MPI_INT,p,TAG_TASK,MPI_COMM_WORLD);
            }
        }

        
        int *recv_buf=(int *)malloc((WIDTH+1)*sizeof(int));

        while(rows_done<HEIGHT) {
            MPI_Status status;
            MPI_Recv(recv_buf,WIDTH+1,MPI_INT,MPI_ANY_SOURCE,
                     TAG_RESULT,MPI_COMM_WORLD,&status);

            int worker=status.MPI_SOURCE;
            int row=recv_buf[0];

            
            for(int j=0;j<WIDTH;j++) {
                image[row][j]=recv_buf[j+1];
            }
            rows_done++;

            
            if(next_row<HEIGHT) {
                MPI_Send(&next_row,1,MPI_INT,worker,TAG_TASK,MPI_COMM_WORLD);
                next_row++;
            } else {
                int stop=-1;
                MPI_Send(&stop,1,MPI_INT,worker,TAG_TASK,MPI_COMM_WORLD);
            }
        }

        double t_end=MPI_Wtime();
        double total_time=t_end-t_start;

        save_pgm("mandelbrot_dynamic.pgm",image);
        printf("[Dynamic] Total time with %d processes: %f s\n",size,total_time);

        free(recv_buf);
    } else {
      
        struct complex c;
        int *send_buf=(int *)malloc((WIDTH+1)*sizeof(int));

        while(1){
            int row;
            MPI_Recv(&row,1,MPI_INT,0,TAG_TASK,MPI_COMM_WORLD,MPI_STATUS_IGNORE);

            if(row<0) {
                break;
            }

            
            send_buf[0]=row;  
            for(int j=0;j<WIDTH;j++) {
                c.real=(j-WIDTH/2.0)*4.0/WIDTH;
                c.imag=(row-HEIGHT/2.0)*4.0/HEIGHT;
                send_buf[j+1]=cal_pixel(c);
            }

            
            MPI_Send(send_buf,WIDTH+1,MPI_INT,0,TAG_RESULT,MPI_COMM_WORLD);
        }

        free(send_buf);
    }

    MPI_Finalize();
    return 0;
}
